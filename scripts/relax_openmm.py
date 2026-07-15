#!/usr/bin/env python3
"""Fast CUDA/PME relaxation for RhoFold PDB predictions.

This script is intentionally independent of the legacy RhoFold Python
environment so it can run with a recent OpenMM release.
"""

import argparse
import logging
import random
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import openmm as mm
import openmm.app as app
from openmm import unit


LOGGER = logging.getLogger("RhoFold fast relax")


@contextmanager
def timed(label):
    start = time.perf_counter()
    yield
    LOGGER.info("%-24s %.3f s", label, time.perf_counter() - start)


def rewrite_rhofold_pdb(input_path, output_path):
    """Add AMBER RNA terminal residue names and remove the first 5' phosphate."""
    lines = input_path.read_text().splitlines(keepends=True)
    residue_ids = []
    for line in lines:
        fields = line.split()
        if len(fields) > 5 and fields[0] == "ATOM":
            residue_ids.append(int(fields[5]))

    if not residue_ids:
        raise ValueError("No ATOM records were found in %s" % input_path)

    first_residue = min(residue_ids)
    last_residue = max(residue_ids)
    with output_path.open("w") as handle:
        for line in lines:
            fields = line.split()
            if len(fields) <= 5 or fields[0] != "ATOM":
                continue

            atom_name = fields[2]
            residue_id = int(fields[5])
            if residue_id == first_residue and "P" in atom_name:
                continue

            chars = list(line)
            if residue_id == first_residue:
                chars[18:20] = chars[19:20] + ["5"]
            elif residue_id == last_residue:
                chars[18:20] = chars[19:20] + ["3"]
            handle.write("".join(chars))


def write_rna_without_hydrogens(input_path, output_path):
    """Keep the relaxed RNA heavy atoms while discarding water, ions, and H."""
    with input_path.open() as source, output_path.open("w") as target:
        for line in source:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            if element == "H" or atom_name.startswith("H"):
                continue
            target.write(line)
        target.write("END\n")


def platform_properties(platform_name, device, precision):
    if platform_name in ("CUDA", "OpenCL"):
        return {"DeviceIndex": str(device), "Precision": precision}
    return {}


def relax(args):
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else input_path.parent / ("relaxed_%d_model.pdb" % args.steps)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path == input_path:
        raise ValueError("Input and output paths must be different")
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.padding_nm <= 0:
        raise ValueError("--padding-nm must be positive")

    random.seed(args.seed)
    total_start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as tmp_dir:
        tmp_dir = Path(tmp_dir)
        rewritten_path = tmp_dir / "rhofold_amber_input.pdb"
        full_output_path = tmp_dir / "relaxed_with_solvent.pdb"

        with timed("Rewrite input"):
            rewrite_rhofold_pdb(input_path, rewritten_path)

        with timed("Build solvated model"):
            pdb = app.PDBFile(str(rewritten_path))
            modeller = app.Modeller(pdb.topology, pdb.positions)
            forcefield = app.ForceField(
                "amber14-all.xml", "amber14/tip3pfb.xml"
            )
            modeller.addHydrogens(forcefield)
            solute_atoms = modeller.topology.getNumAtoms()
            modeller.addSolvent(
                forcefield, padding=args.padding_nm * unit.nanometer
            )
            total_atoms = modeller.topology.getNumAtoms()
        LOGGER.info(
            "Atoms: %d solute with H; %d including solvent/ions",
            solute_atoms,
            total_atoms,
        )

        methods = {
            "PME": app.PME,
            "CutoffPeriodic": app.CutoffPeriodic,
            "NoCutoff": app.NoCutoff,
        }
        with timed("Create force system"):
            system = forcefield.createSystem(
                modeller.topology,
                nonbondedMethod=methods[args.nonbonded_method],
                nonbondedCutoff=args.cutoff_nm * unit.nanometer,
                constraints=app.HBonds,
            )

        platform = mm.Platform.getPlatformByName(args.platform)
        properties = platform_properties(
            args.platform, args.device, args.precision
        )
        integrator = mm.LangevinMiddleIntegrator(
            300 * unit.kelvin,
            1 / unit.picosecond,
            0.002 * unit.picoseconds,
        )
        with timed("Create GPU context"):
            simulation = app.Simulation(
                modeller.topology,
                system,
                integrator,
                platform,
                properties,
            )
            simulation.context.setPositions(modeller.positions)

        actual_properties = {}
        for name in ("DeviceIndex", "DeviceName", "Precision"):
            if name in platform.getPropertyNames():
                actual_properties[name] = platform.getPropertyValue(
                    simulation.context, name
                )
        LOGGER.info(
            "Platform: %s %s; method=%s; OpenMM=%s",
            platform.getName(),
            actual_properties,
            args.nonbonded_method,
            mm.version.version,
        )

        with timed("Energy minimization"):
            simulation.minimizeEnergy(
                tolerance=(
                    args.tolerance_kj_mol_nm
                    * unit.kilojoule_per_mole
                    / unit.nanometer
                ),
                maxIterations=args.steps,
            )

        state = simulation.context.getState(getPositions=True, getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(
            unit.kilocalorie_per_mole
        )
        with timed("Write relaxed RNA"):
            with full_output_path.open("w") as handle:
                app.PDBFile.writeFile(
                    simulation.topology, state.getPositions(), handle
                )
            write_rna_without_hydrogens(full_output_path, output_path)

    LOGGER.info("Energy at minimum: %.3f kcal/mol", energy)
    LOGGER.info(
        "Completed in %.3f s: %s",
        time.perf_counter() - total_start,
        output_path,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Relax a RhoFold PDB with modern OpenMM, CUDA, and PME."
    )
    parser.add_argument("--input", required=True, help="RhoFold unrelaxed PDB")
    parser.add_argument(
        "--output",
        help="Output PDB; default: relaxed_<steps>_model.pdb beside input",
    )
    parser.add_argument(
        "--steps", type=int, default=1000, help="Maximum minimizer iterations"
    )
    parser.add_argument(
        "--platform",
        choices=("CUDA", "OpenCL", "CPU"),
        default="CUDA",
    )
    parser.add_argument("--device", default="0", help="OpenMM GPU index")
    parser.add_argument(
        "--precision",
        choices=("single", "mixed", "double"),
        default="single",
    )
    parser.add_argument("--padding-nm", type=float, default=1.0)
    parser.add_argument("--cutoff-nm", type=float, default=1.0)
    parser.add_argument(
        "--nonbonded-method",
        choices=("PME", "CutoffPeriodic", "NoCutoff"),
        default="PME",
    )
    parser.add_argument(
        "--tolerance-kj-mol-nm", type=float, default=10.0
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s: %(message)s",
    )
    relax(parse_args())


if __name__ == "__main__":
    main()
