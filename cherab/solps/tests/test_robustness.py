import os
import tempfile
import unittest
import warnings
from io import StringIO
from unittest import mock

import numpy as np
from scipy.io import netcdf_file

from cherab.solps import SOLPSMesh, SOLPSSimulation, load_solps_from_balance
from cherab.solps.b2.parse_b2_block_file import load_b2f_file
from cherab.solps.eirene.parser.utility import read_labelled_block44, read_unlabelled_block44
from cherab.solps.solps_2d_functions import SOLPSFunction2D, SOLPSVectorFunction2D
from cherab.solps.solps_plasma import b2_flux_to_velocity, eirene_flux_to_velocity
from cherab.solps.tests.test_mesh import create_test_mesh


class TestRobustness(unittest.TestCase):
    """
    Test handling of unusual input data.
    """

    mesh, _, _, _ = create_test_mesh()

    def test_array_memory_layout(self):
        """Fortran-ordered and non-contiguous arrays must be accepted."""
        mesh = self.mesh
        shapes = {
            'electron_temperature': (), 'ion_temperature': (), 'neutral_temperature': (1,), 'electron_density': (),
            'electron_velocities': (3,), 'electron_velocities_cylindrical': (3,), 'species_density': (2,),
            'velocities': (2, 3), 'velocities_cylindrical': (2, 3), 'b_field': (3,), 'b_field_cylindrical': (3,),
            'total_radiation': (), 'halpha_mol_radiation': (), 'halpha_total_radiation': (),
        }
        sim = SOLPSSimulation(mesh, [('hydrogen', 0), ('hydrogen', 1)])
        for name, shape in shapes.items():
            values = np.random.default_rng(1).random(shape + (mesh.ny, mesh.nx + 2))
            for layout, array in {'fortran': np.asfortranarray(values[..., 1:-1]), 'slice': values[..., 1:-1]}.items():
                with self.subTest(name=name, layout=layout):
                    setattr(sim, name, array)
                    np.testing.assert_array_equal(getattr(sim, name), array)

        geometry = [np.asfortranarray(a) for a in (mesh.vertex_coordinates, mesh.triangles, mesh.triangle_to_grid_map)]
        values = np.asfortranarray(np.random.default_rng(1).random((3, mesh.ny, mesh.nx)))
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        self.assertEqual(SOLPSFunction2D(*geometry, np.asfortranarray(values[0]))(r, z), values[0, 2, 3])
        self.assertEqual(SOLPSVectorFunction2D(*geometry, values)(r, z).x, values[0, 2, 3])

    def test_read_only_array(self):
        """Read-only arrays must be accepted."""
        mesh = self.mesh
        values = np.random.default_rng(1).random((3, mesh.ny, mesh.nx))
        values.flags.writeable = False
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        sim.electron_density = values[0]
        sim.b_field_cylindrical = values
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        self.assertEqual(sim.electron_density_f2d(r, z), values[0, 2, 3])
        self.assertEqual(sim.b_field_cylindrical_f2d(r, z).y, values[1, 2, 3])

    def test_array_sharing(self):
        """C-contiguous float64 arrays must be shared with the interpolators, other arrays must be copied."""
        mesh = self.mesh
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        for order, expected in (('C', 7.), ('F', 1.)):
            with self.subTest(order=order):
                density = np.ones((mesh.ny, mesh.nx), order=order)
                b_field = np.ones((3, mesh.ny, mesh.nx), order=order)
                sim.electron_density = density
                sim.b_field_cylindrical = b_field
                density[:] = 7.
                b_field[:] = 7.
                self.assertEqual(sim.electron_density_f2d(r, z), expected)
                self.assertEqual(sim.b_field_cylindrical_f2d(r, z).y, expected)

        # the interpolators use a separate array for these attributes, so the input is never copied
        for name, shape in {'electron_velocities': (3,), 'velocities': (1, 3), 'b_field': (3,)}.items():
            with self.subTest(name=name):
                values = np.ones(shape + (mesh.ny, mesh.nx), order='F')
                setattr(sim, name, values)
                self.assertIs(getattr(sim, name), values)

    def test_interpolator_data_shape(self):
        """Arrays that do not cover the grid must be rejected instead of reading outside of their memory."""
        mesh = self.mesh
        geometry = (mesh.vertex_coordinates, mesh.triangles, mesh.triangle_to_grid_map)
        scalar = SOLPSFunction2D(*geometry, np.ones((mesh.ny, mesh.nx)))
        vector = SOLPSVectorFunction2D(*geometry, np.ones((3, mesh.ny, mesh.nx)))
        for shape in ((1, 1), (mesh.ny - 1, mesh.nx), (mesh.ny, mesh.nx - 1)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    SOLPSFunction2D(*geometry, np.ones(shape))
                with self.assertRaises(ValueError):
                    SOLPSFunction2D.instance(scalar, np.ones(shape))
                with self.assertRaises(ValueError):
                    SOLPSVectorFunction2D(*geometry, np.ones((3,) + shape))
                with self.assertRaises(ValueError):
                    SOLPSVectorFunction2D.instance(vector, np.ones((3,) + shape))
        with self.assertRaises(ValueError):
            SOLPSVectorFunction2D(*geometry, np.ones((2, mesh.ny, mesh.nx)))
        with self.assertRaises(ValueError):
            SOLPSFunction2D(*geometry, np.ones((3, mesh.ny, mesh.nx)))
        with self.assertRaises(ValueError):
            SOLPSVectorFunction2D(*geometry, np.ones((mesh.ny, mesh.nx)))

        # arrays larger than the grid are accepted
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        values = np.random.default_rng(1).random((3, mesh.ny + 1, mesh.nx + 2))
        self.assertEqual(SOLPSFunction2D(*geometry, values[0])(r, z), values[0, 2, 3])
        self.assertEqual(SOLPSVectorFunction2D(*geometry, values)(r, z).x, values[0, 2, 3])

    def test_interpolator_map_shape(self):
        """The map must have a pair of grid indices for each triangle."""
        mesh = self.mesh
        grid_map = mesh.triangle_to_grid_map
        for name, wrong_map in {'missing triangle': grid_map[:-1], 'one index': grid_map[:, :1],
                                'three indices': grid_map[:, [0, 1, 1]], 'flat': grid_map[:, 0]}.items():
            with self.subTest(map=name):
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((mesh.ny, mesh.nx)))
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSVectorFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((3, mesh.ny, mesh.nx)))

    def test_interpolator_map_indices(self):
        """Negative indices and indices that do not fit in int32 must be rejected before the conversion."""
        mesh = self.mesh
        for index in (-1, 2**32, -2**32):
            wrong_map = mesh.triangle_to_grid_map.astype(np.int64)
            wrong_map[0, 0] = index
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((mesh.ny, mesh.nx)))
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSVectorFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((3, mesh.ny, mesh.nx)))

    def test_interpolator_restored_state(self):
        """Restoring the state must not bypass the checks."""
        mesh = self.mesh
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        values = np.random.default_rng(1).random((3, mesh.ny, mesh.nx))
        geometry = (mesh.vertex_coordinates, mesh.triangles, mesh.triangle_to_grid_map)
        for cls, data, wrong_data in ((SOLPSFunction2D, values[0], values[0, :1, :1]),
                                      (SOLPSVectorFunction2D, values, values[:2])):
            data, grid_map, kdtree = cls(*geometry, data).__getstate__()
            with self.subTest(cls=cls.__name__):
                function = cls.__new__(cls)
                function.__setstate__((data, grid_map, kdtree))
                value = function(r, z)
                self.assertEqual(value if cls is SOLPSFunction2D else value.x, values[0, 2, 3])
                for state in ((wrong_data, grid_map, kdtree), (data, grid_map[:-1], kdtree),
                              (data, grid_map - 1, kdtree), (data, grid_map, None)):
                    with self.assertRaises(ValueError):
                        cls.__new__(cls).__setstate__(state)

    def test_mesh_neighbour_shape_message(self):
        """Wrong shape of neighbiy must be reported."""
        mesh = self.mesh
        with self.assertRaisesRegex(ValueError, 'neighbiy'):
            SOLPSMesh(mesh.r, mesh.z, mesh.vol, mesh.neighbix, mesh.neighbiy[:, 1:])

    def test_zero_toroidal_field(self):
        """Toroidal velocity must be zero without toroidal field and agree with the parallel velocity elsewhere."""
        mesh = self.mesh
        sim = SOLPSSimulation(mesh, [('hydrogen', 0), ('helium', 0)])
        sim.species_density = np.full((2, mesh.ny, mesh.nx), 1.e19)
        b_field = np.ones((3, mesh.ny, mesh.nx))
        b_field[1] = 3.
        b_field[1, :, ::2] = -2.
        b_field[1, 2, 3] = 0
        sim.b_field_cylindrical = b_field
        has_field = b_field[1] != 0
        flux = np.full((2, mesh.ny, mesh.nx), 1.e20)
        parallel_velocity = np.array([1.e3, -2.e3])[:, None, None] * np.ones_like(flux)
        for function in (b2_flux_to_velocity, eirene_flux_to_velocity):
            with self.subTest(function=function.__name__), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                velocity = function(sim, flux, flux, parallel_velocity)
                self.assertTrue(np.all(np.isfinite(velocity)))
                np.testing.assert_array_equal(velocity[:, 1, 2, 3], 0)
                projection = (velocity * b_field).sum(1) / np.sqrt((b_field**2).sum(0))
                np.testing.assert_allclose(projection[:, has_field], parallel_velocity[:, has_field])

    def test_balance_netcdf_reader(self):
        """balance.nc must be read without using the deprecated scipy.io.netcdf namespace."""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'balance.nc')
            with netcdf_file(path, 'w') as nc:
                for name, size in [('y', 4), ('x', 4), ('corner', 4), ('species_id', 2), ('length', 2)]:
                    nc.createDimension(name, size)

                def add(name, dimensions, values, dtype='d'):
                    nc.createVariable(name, dtype, dimensions)[:] = values

                add('am', ('species_id',), [2, 2])
                add('za', ('species_id',), [0, 1])
                add('species', ('species_id', 'length'), np.array([list('D0'), list('D+')], dtype='S1'), 'c')
                y, x = np.indices((4, 4))
                cells = ('y', 'x')
                add('crx', ('corner', *cells), 1. + np.array([x, x + 1, x, x + 1]))
                add('cry', ('corner', *cells), [y, y, y + 1, y + 1])
                add('vol', cells, np.pi * (2 * x + 3))
                for side, dx, dy in [('left', -1, 0), ('right', 1, 0), ('bottom', 0, -1), ('top', 0, 1)]:
                    add(side + 'ix', cells, x - 1 + dx, 'i')
                    add(side + 'iy', cells, y - 1 + dy, 'i')
                add('bb', ('corner', *cells), np.array([0, 0, 1, 1])[:, None, None])
                add('ne', cells, 1.e19)
                add('te', cells, 1.e-18)
                add('ti', cells, 1.e-18)
                add('na', ('species_id', *cells), 1.e19)
                add('ua', ('species_id', *cells), 0.)

            with warnings.catch_warnings():
                warnings.filterwarnings('error', category=DeprecationWarning, message=r'.*scipy\.io\.netcdf\b.*')
                sim = load_solps_from_balance(path)
            np.testing.assert_array_equal(sim.electron_density, 1.e19)

    def test_truncated_fort44(self):
        # Bound reads so a regression cannot hang the test suite.
        stream = mock.Mock()
        stream.readline.side_effect = ['1.0\n', '']
        with self.assertRaisesRegex(ValueError, 'expected 2 values, found 1'):
            read_unlabelled_block44(stream, 1, 2, 1)

        header = '*eirene data field dab2 with size 2\n'
        for ending in ('', header):
            with self.subTest(ending=ending), self.assertRaisesRegex(ValueError, 'dab2.*expected 2 values, found 1'):
                read_labelled_block44(StringIO(header + '1.0\n' + ending))
        stream = StringIO(header + '1.0\n  \n2.0\n')
        np.testing.assert_array_equal(read_labelled_block44(stream)['dab2'], [1., 2.])
        with self.assertRaises(EOFError):
            read_labelled_block44(stream)

    def test_fort44_short_wall_tally(self):
        wall = '*eirene data field wldna(  1) with size 3\n1 2\n'
        stream = StringIO(wall + '*eirene data field eneutrad with size 1\n5\n')
        np.testing.assert_array_equal(read_labelled_block44(stream)['wldna(1)'], [1., 2., 0.])
        np.testing.assert_array_equal(read_labelled_block44(stream)['eneutrad'], [5.])
        with self.assertRaisesRegex(ValueError, 'expected 3 values, found 2'):
            read_labelled_block44(StringIO(wall))

    def test_b2_file_is_closed(self):
        """B2 files must be closed after reading, also if reading fails."""
        header = 'VERSION\n*cf: int 3 nx,ny,ns\n1 1 1\n*cf: char 120 label\ntest\n'
        opened = []

        def open_file(*args, **kwargs):
            opened.append(open(*args, **kwargs))
            return opened[-1]

        with tempfile.TemporaryDirectory() as path:
            filename = os.path.join(path, 'b2fstate')
            with mock.patch('cherab.solps.b2.parse_b2_block_file.open', open_file, create=True):
                with open(filename, 'w') as fhandle:
                    fhandle.write(header + '*cf: real 1 zn\n1.0\n')
                _, info, _ = load_b2f_file(filename)
                self.assertEqual(info['zn'], 1.)
                with open(filename, 'w') as fhandle:
                    fhandle.write(header + '*cf: real wrong zn\n1.0\n')
                with self.assertRaises(ValueError):
                    load_b2f_file(filename)
        self.assertEqual([fhandle.closed for fhandle in opened], [True, True])

    def test_b2_block_sizes(self):
        header = 'VERSION\n*cf: int 3 nx,ny,ns\n1 1 1\n*cf: char 120 label\ntest\n'
        with tempfile.TemporaryDirectory() as path:
            filename = os.path.join(path, 'b2fstate')
            for block, error in [
                ('*cf: real 2 zn\n1.0\n', 'zn.*expected 2 values, found 1'),
                ('*cf: real 9 ne\n1.0 2.0\n', 'ne.*expected 9 values, found 2'),
                ('*cf: int 1 isymm\n1 2\n*cf: int 0 empty\n', 'isymm.*expected 1 values, found 2'),
            ]:
                with self.subTest(block=block), self.assertRaisesRegex(ValueError, error):
                    with open(filename, 'w') as stream:
                        stream.write(header + block)
                    load_b2f_file(filename)

            with open(filename, 'w') as stream:
                stream.write(header + '*cf: char 80 title\ntest case\n*cf: real 0 empty\n')
            _, info, _ = load_b2f_file(filename)
            self.assertEqual(info['title'], 'test case')
            self.assertEqual(info['empty'].size, 0)


if __name__ == '__main__':
    unittest.main()
