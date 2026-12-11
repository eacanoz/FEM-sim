"""Runs every automated test suite in Test/ and returns a non-zero exit code if any fails.

Usage (from the project root):
    python run_tests.py
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    "Test/test_analytic.py",
    "Test/test_vectorized.py",
    "Test/test_solvers.py",
    "Test/test_2d_poisson.py",
    "Test/test_foundation.py",
    "Test/test_species.py",
    "Test/test_nonlinear_transient.py",
    "Test/test_nonlinear_diffusion.py",
    "Test/test_coupling.py",
    "Test/test_multifield_diffusion.py",
    "Test/test_transport_extensions.py",
    "Test/test_darcy_extensions.py",
    "Test/test_fitting_datasheets.py",
    "Test/test_oblique_walls.py",
    "Test/test_flow_limits.py",
    "Test/test_turbulence_options.py",
    "Test/test_viscoelastic_limits.py",
    "Test/test_mesh_quality.py",
    "Test/test_free_surface_limits.py",
    "Test/test_hele_shaw_limits.py",
    "Test/test_flat_die.py",
    "Test/test_mold_filling_limits.py",
    "Test/test_convection_supg.py",
    "Test/test_triangles_gmsh.py",
    "Test/test_cad_import.py",
    "Test/test_solver_scaling_output.py",
    "Test/test_auto_solver.py",
    "Test/test_fluids_foundation.py",
    "Test/test_stokes.py",
    "Test/test_navier_stokes.py",
    "Test/test_non_newtonian.py",
    "Test/test_axisymmetric.py",
    "Test/test_transient_flow.py",
    "Test/test_buoyancy.py",
    "Test/test_turbulence.py",
    "Test/test_nonlinear_globalization.py",
    "Test/test_sst.py",
    "Test/test_modified_newton.py",
    "Test/test_taylor_hood.py",
    "Test/test_time_and_scale.py",
    "Test/test_regions_pressure.py",
    "Test/test_viscoelastic.py",
    "Test/test_slip_ptt.py",
    "Test/test_quadratic_gaps.py",
    "Test/test_fitting.py",
    "Test/test_viscoelastic_thermal.py",
    "Test/test_free_surface.py",
    "Test/test_free_surface_3d.py",
    "Test/test_mesh_motion.py",
    "Test/test_ale.py",
    "Test/test_moving_body.py",
    "Test/test_mixing.py",
    "Test/test_moving_heat.py",
    "Test/test_extruder.py",
    "Test/test_plasticating.py",
    "Test/test_rotating_frame.py",
    "Test/test_moving_free_surface.py",
    "Test/test_remesh.py",
    "Test/test_remesh_3d.py",
    "Test/test_level_set.py",
    "Test/test_mold_filling.py",
    "Test/test_mold_filling_thermal.py",
    "Test/test_mold_filling_3d.py",
    "Test/test_mold_filling_weld.py",
    "Test/test_compressible.py",
    "Test/test_hele_shaw.py",
    "Test/test_hele_shaw_thermal.py",
    "Test/test_hele_shaw_packing.py",
    "Test/test_hele_shaw_crystallization.py",
    "Test/test_3d_foundation.py",
    "Test/test_3d_scalars.py",
    "Test/test_3d_flow.py",
    "Test/test_3d_polymer.py",
    "Test/test_3d_viscoelastic.py",
    "Test/test_3d_turbulence.py",
    "Test/test_hele_shaw_surface.py",
    "Test/test_hele_shaw_batch.py",
    "Test/test_dual_domain.py",
    "Test/test_runners.py",
    "Test/test_cold_runner.py",
    "Test/test_fiber_orientation.py",
    "Test/test_hele_shaw_fibers.py",
    "Test/test_mold.py",
    "Test/test_cycle.py",
    "Test/test_cooling.py",
    "Test/test_elasticity.py",
    "Test/test_warpage.py",
    "Test/test_micromechanics.py",
    "Test/test_part_warpage.py",
    "Test/test_membrane.py",
    "Test/test_parison.py",
    "Test/test_membrane3d.py",
    "Test/test_wall_warpage.py",
    "Test/test_flow_kernel.py",
    "Test/test_law_kernel.py",
    "Test/test_interface.py",
    "Test/test_monitoring.py",
    "Test/test_material_files.py",
    "Test/test_cases.py",
    "Test/test_server.py",
    "Test/test_meshview.py",
    "Test/test_desktop.py",
    "Test/test_model_builder.py",
    "Test/test_model_server.py",
    "Test/test_model_polymers.py",
    "Test/test_applications.py",
    "Test/test_viewer_report.py",
    "Test/test_post_plot.py",
    "Test/test_post_analysis.py",
    "Test/test_post_animation.py",
    "Test/test_post_presets.py",
    "Test/test_post_report.py",
    "Test/test_mesh_arrays.py",
]


def main():
    env = dict(os.environ, MPLBACKEND="Agg")
    failed = []

    for suite in SUITES:
        print(f"== {suite}")
        result = subprocess.run([sys.executable, os.path.join(ROOT, suite)], cwd=ROOT, env=env,
                                capture_output=True, text=True)

        # Show the test lines only (the simulator logs INFO lines to stderr)
        for line in result.stdout.splitlines():
            if line.startswith(("PASS", "FAIL")) or "passed" in line or line.startswith("   "):
                print(line)

        if result.returncode != 0:
            failed.append(suite)
            print(result.stderr[-2000:])

    print()
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1

    print(f"All {len(SUITES)} suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
