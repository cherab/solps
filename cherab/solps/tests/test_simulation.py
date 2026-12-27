import unittest

import pickle
import numpy as np
from numpy.random import default_rng

from cherab.solps import SOLPSMesh, SOLPSSimulation
from cherab.solps.solps_plasma import b2_flux_to_velocity, eirene_flux_to_velocity
from cherab.solps.tests.test_mesh import create_test_mesh


def create_test_simulation():
    # Creating a test SOLPSSimulation
    mesh, rho, beta, r0 = create_test_mesh()
    nx = mesh.nx
    ny = mesh.ny

    species_list = [('hydrogen', 0), ('hydrogen', 1)]
    sim = SOLPSSimulation(mesh, species_list)
    rng = default_rng(seed=42)
    b0 = 1.
    b_field = np.zeros((3, ny, nx))
    b_field[2] = b0 * r0 / (r0 + 0.5 * (rho[:-1] + rho[1:])[:, None] * np.cos(0.5 * (beta[:-1] + beta[1:]))[None, :])
    b_field[0] = 0.01 * (rng.random((ny, nx)) - 0.5)
    b_field[1] = 0.01 * (rng.random((ny, nx)) - 0.5)
    sim.b_field = b_field
    sim.electron_temperature = 1.e3 * (1 - (rho[:-1, None] - rho[0]) / (rho[-1] - rho[0])) + 1.e2 * (rng.random((ny, nx)) - 0.5)
    sim.electron_density = 1.e19 * (1 - (rho[:-1, None] - rho[0]) / (rho[-1] - rho[0])) + 1.e18 * (rng.random((ny, nx)) - 0.5)
    electron_velocities = 1.e4 * rng.random((3, ny, nx))
    electron_velocities[2] += 1.e5
    sim.electron_velocities = electron_velocities
    sim.ion_temperature = sim.electron_temperature
    sim.neutral_temperature = 0.1 * sim.ion_temperature[None, :, :]
    sim.species_density = np.zeros((2, ny, nx))
    sim.species_density[0] = 0.1 * sim.electron_density[::-1, :]
    sim.species_density[1] = sim.electron_density
    velocities = 1.e4 * rng.random((2, 3, ny, nx))
    velocities[1, 2] -= 1.e5
    sim.velocities = velocities

    return sim


def create_flux_test_simulation(density, distortion=0.):
    """
    Creates a simulation on a simple grid, which is not a realistic tokamak geometry.
    The poloidal index ix increases along R and the radial index iy increases along Z.

    The cells are unit squares if distortion is zero. Otherwise, the vertices are randomly
    displaced by up to the given distance, so the cells become irregular quadrilaterals.
    """
    ny, nx = density.shape
    rng = default_rng(seed=2)
    vertex_z, vertex_r = np.indices((ny + 1, nx + 1), dtype=float)
    vertex_r += 2. + distortion * rng.uniform(-1, 1, vertex_r.shape)
    vertex_z += distortion * rng.uniform(-1, 1, vertex_z.shape)
    r, z = (np.array([v[:-1, :-1], v[:-1, 1:], v[1:, :-1], v[1:, 1:]]) for v in (vertex_r, vertex_z))

    # neighbours: left, bottom, right, top
    iy, ix = np.indices((ny, nx))
    neighbix = np.array([ix - 1, ix, ix + 1, ix])
    neighbiy = np.array([iy, iy - 1, iy, iy + 1])
    outside = (neighbix < 0) | (neighbix >= nx) | (neighbiy < 0) | (neighbiy >= ny)
    neighbix[outside] = -1
    neighbiy[outside] = -1

    sim = SOLPSSimulation(SOLPSMesh(r, z, np.ones((ny, nx)), neighbix, neighbiy), [('hydrogen', 1)])
    sim.species_density = density[None]
    b_field = np.zeros((3, ny, nx))
    b_field[0], b_field[1], b_field[2] = 0.3, 2., 0.2
    sim.b_field_cylindrical = b_field

    return sim


class TestSOLPSSimulation(unittest.TestCase):
    """
    Test SOLPSSimulation.
    """

    sim = create_test_simulation()

    def test_array_like_inputs(self):
        """NumPy 2 must allow lists and arrays requiring dtype conversion."""
        sim = create_test_simulation()
        fields = (
            'electron_temperature', 'ion_temperature', 'neutral_temperature',
            'electron_density', 'electron_velocities', 'electron_velocities_cylindrical',
            'species_density', 'velocities', 'velocities_cylindrical',
            'b_field', 'b_field_cylindrical', 'total_radiation',
            'halpha_mol_radiation', 'halpha_total_radiation',
        )
        for field in fields:
            original = getattr(sim, field)
            shape = original.shape if original is not None else (sim.mesh.ny, sim.mesh.nx)
            values = np.ones(shape, dtype=np.int32)
            for value in (values, values.tolist()):
                with self.subTest(field=field, input_type=type(value).__name__):
                    setattr(sim, field, value)
                    result = getattr(sim, field)
                    self.assertEqual(result.dtype, np.float64)
                    np.testing.assert_array_equal(result, values)

    def test_interpolator_shares_data(self):
        """Editing a supplied float64 array must update its interpolator."""
        sim = create_test_simulation()
        values = np.ones((sim.mesh.ny, sim.mesh.nx), dtype=np.float64)
        sim.electron_density = values
        self.assertIs(sim.electron_density, values)
        values[0, 0] = 42.
        self.assertEqual(sim.electron_density_f2d(sim.mesh.cr[0, 0], sim.mesh.cz[0, 0]), 42.)

    def test_vector_transform(self):
        """ Tests vector transforms (poloidal <--> cylindrical)"""

        test_list = []
        # save a copy of sim.b_field
        b_field = self.sim.b_field
        # this creates a new array at sim.b_field
        self.sim.b_field_cylindrical = self.sim.b_field_cylindrical
        # check if the new array is identical to the original one (poloidal --> cylindrical --> poloidal)
        test_list.append(np.allclose(b_field, self.sim.b_field))

        electron_velocities = self.sim.electron_velocities
        self.sim.electron_velocities_cylindrical = self.sim.electron_velocities_cylindrical
        test_list.append(np.allclose(electron_velocities, self.sim.electron_velocities))

        velocities = self.sim.velocities
        self.sim.velocities_cylindrical = self.sim.velocities_cylindrical
        test_list.append(np.allclose(velocities, self.sim.velocities))

        return self.assertTrue(np.all(test_list))

    def test_pickle(self):
        sim1 = self.sim
        sim2 = pickle.loads(pickle.dumps(sim1))

        test_list = []
        test_list.append(sim1.species_list == sim2.species_list)
        test_list.append(sim1.neutral_list == sim2.neutral_list)

        test_list.append(np.array_equiv(sim1.b_field_cylindrical, sim2.b_field_cylindrical))
        test_list.append(np.array_equiv(sim1.electron_temperature, sim2.electron_temperature))
        test_list.append(np.array_equiv(sim1.ion_temperature, sim2.ion_temperature))
        test_list.append(np.array_equiv(sim1.neutral_temperature, sim2.neutral_temperature))
        test_list.append(np.array_equiv(sim1.electron_density, sim2.electron_density))
        test_list.append(np.array_equiv(sim1.electron_velocities_cylindrical, sim2.electron_velocities_cylindrical))
        test_list.append(np.array_equiv(sim1.species_density, sim2.species_density))
        test_list.append(np.array_equiv(sim1.velocities_cylindrical, sim2.velocities_cylindrical))

        test_list.append(np.allclose(sim1.b_field, sim2.b_field))
        test_list.append(np.allclose(sim1.electron_velocities, sim2.electron_velocities))
        test_list.append(np.allclose(sim1.velocities, sim2.velocities))

        return self.assertTrue(np.all(test_list))

    def test_b2_flux_directions_are_independent(self):
        """Poloidal flux must not change the velocity obtained from radial flux, and vice versa."""
        rng = default_rng(seed=1)
        sim = create_flux_test_simulation(1.e19 * (1. + rng.random((4, 5))))  # non-uniform to detect wrong upstream density
        zeros = np.zeros((1, 4, 5))
        poloidal = 1.e21 * (1. + rng.random((1, 4, 5)))
        radial = 1.e21 * (1. + rng.random((1, 4, 5)))
        for poloidal_sign in (-1, 1):
            for radial_sign in (-1, 1):
                with self.subTest(poloidal_sign=poloidal_sign, radial_sign=radial_sign):
                    both = b2_flux_to_velocity(sim, poloidal_sign * poloidal, radial_sign * radial, zeros)
                    separate = (b2_flux_to_velocity(sim, poloidal_sign * poloidal, zeros, zeros) +
                                b2_flux_to_velocity(sim, zeros, radial_sign * radial, zeros))
                    np.testing.assert_allclose(both, separate, rtol=1.e-12, atol=1.e-9)

    def test_b2_flux_uniform_flow(self):
        """Fluxes of a uniform flow must give back the velocity of this flow for any cell shape."""
        density = 1.e19 * (1. + default_rng(seed=3).random((4, 5)))
        # densities in the left and bottom neighbours, any value where there is no neighbour
        density_left = np.roll(density, 1, axis=1)
        density_bottom = np.roll(density, 1, axis=0)
        for distortion in (0., 0.25):
            sim = create_flux_test_simulation(density, distortion)
            mesh = sim.mesh
            b_unit = sim.b_field_cylindrical[:, 0, 0] / np.linalg.norm(sim.b_field_cylindrical[:, 0, 0])
            # unit normals to the left and bottom faces in RZ
            normal_left = np.array([mesh.radial_basis_vector[1], -mesh.radial_basis_vector[0]])
            normal_bottom = np.array([-mesh.poloidal_basis_vector[1], mesh.poloidal_basis_vector[0]])
            flows = {
                'poloidal': np.array([100., 0., 0.]),
                'radial': np.array([0., 0., -50.]),
                'oblique': np.array([100., 30., 50.]),
                'parallel': 1.e4 * b_unit,
            }
            for name, velocity in flows.items():
                with self.subTest(distortion=distortion, flow=name):
                    # the flux carries the density of the cell it comes from
                    velocity_left = np.tensordot(velocity[[0, 2]], normal_left, 1)
                    velocity_bottom = np.tensordot(velocity[[0, 2]], normal_bottom, 1)
                    poloidal_flux = np.where(velocity_left > 0, density_left, density) * velocity_left * mesh.poloidal_area
                    radial_flux = np.where(velocity_bottom > 0, density_bottom, density) * velocity_bottom * mesh.radial_area
                    result = b2_flux_to_velocity(sim, poloidal_flux[None], radial_flux[None],
                                                 np.full((1, 4, 5), velocity @ b_unit))
                    expected = np.broadcast_to(velocity[:, None, None], (3, 4, 5))
                    np.testing.assert_allclose(result[0], expected, rtol=1.e-10, atol=1.e-8)

    def test_eirene_flux_uniform_flow(self):
        """
        Fluxes of a uniform flow must give back the velocity of this flow for any cell shape.

        Eirene projects the flux on the poloidal direction and on the direction perpendicular to it,
        regardless of the cell shape.
        """
        rng = default_rng(seed=3)
        density = 1.e19 * (1. + rng.random((4, 5)))
        for distortion in (0., 0.25):
            sim = create_flux_test_simulation(density, distortion)
            sim_neutral = SOLPSSimulation(sim.mesh, [('hydrogen', 0)])
            sim_neutral.species_density = density[None]
            sim_neutral.b_field_cylindrical = sim.b_field_cylindrical
            b_unit = sim.b_field_cylindrical[:, 0, 0] / np.linalg.norm(sim.b_field_cylindrical[:, 0, 0])
            # mean angle of the bottom and top edges
            r, z = sim.mesh.r, sim.mesh.z
            angle = 0.5 * (np.arctan2(z[1] - z[0], r[1] - r[0]) + np.arctan2(z[3] - z[2], r[3] - r[2]))
            for velocity in np.array([[1000., 0., 0.], [0., 0., -500.], [1000., 300., 460.]]):
                with self.subTest(distortion=distortion, velocity=velocity):
                    poloidal_flux = density * (velocity[0] * np.cos(angle) + velocity[2] * np.sin(angle))
                    radial_flux = density * (-velocity[0] * np.sin(angle) + velocity[2] * np.cos(angle))
                    result = eirene_flux_to_velocity(sim_neutral, poloidal_flux[None], radial_flux[None],
                                                     np.full((1, 4, 5), velocity @ b_unit))
                    expected = np.broadcast_to(velocity[:, None, None], (3, 4, 5))
                    np.testing.assert_allclose(result[0], expected, rtol=1.e-10, atol=1.e-8)


if __name__ == '__main__':
    unittest.main()
