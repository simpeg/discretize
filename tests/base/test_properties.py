import unittest
import os
import numpy as np
import discretize


def compare_meshes(test, mesh0, mesh1):
    # check some basic properties
    test.assertEqual(
        mesh0.nC,
        mesh1.nC,
        msg=("Number of cells not the same, {} != {}".format(mesh0.nC, mesh1.nC)),
    )

    test.assertTrue(
        (mesh0.x0 == mesh1.x0).all(),
        msg=("x0 different. {} != {}".format(mesh0.x0, mesh1.x0)),
    )

    test.assertEqual(mesh0.nE, mesh1.nE)
    test.assertEqual(mesh0.nF, mesh1.nF)
    test.assertEqual(mesh0.nN, mesh1.nN)

    if hasattr(mesh0, "vnC"):
        test.assertEqual(mesh0.vnC, mesh1.vnC)
        test.assertEqual(mesh0.vnE, mesh1.vnE)
        test.assertEqual(mesh0.vnF, mesh1.vnF)
        test.assertEqual(mesh0.vnN, mesh1.vnN)

    test.assertTrue((mesh0.face_normals == mesh1.face_normals).all())
    test.assertTrue((mesh0.edge_tangents == mesh1.edge_tangents).all())

    if hasattr(mesh0, "h"):
        for i in range(len(mesh0.h)):
            test.assertTrue(
                (mesh0.h[i] == mesh1.h[i]).all(), ("mesh h[{}] different".format(i))
            )

    # check edges, faces, volumes
    test.assertTrue((mesh0.edge_lengths == mesh1.edge_lengths).all())
    test.assertTrue((mesh0.face_areas == mesh1.face_areas).all())
    test.assertTrue((mesh0.cell_volumes == mesh1.cell_volumes).all())

    # Tree mesh specific
    # if hasattr(mesh0, '_cells'):
    #    test.assertTrue(mesh0._cells == mesh1._cells)

    # curvi-specific
    if hasattr(mesh0, "nodes"):
        for i in range(len(mesh0.nodes)):
            test.assertTrue((mesh0.nodes[i] == mesh1.nodes[i]).all())


class TensorTest(unittest.TestCase):
    n = [4, 5, 9]
    x0 = [-0.5, -0.25, 0]

    def setUp(self):
        self.mesh = discretize.TensorMesh(self.n, x0=self.x0)

    def test_save_load(self):
        print("\nTesting save / load of Tensor Mesh ...")
        mesh0 = self.mesh
        f = mesh0.save()
        mesh1 = discretize.load_mesh(f)
        compare_meshes(self, mesh0, mesh1)
        os.remove(f)

    def test_copy(self):
        print("\nTesting copy of Tensor Mesh ...")
        mesh0 = self.mesh
        mesh1 = mesh0.copy()
        compare_meshes(self, mesh0, mesh1)

    def test_base_updates(self):
        with self.assertRaises(AttributeError):
            self.mesh.shape_cells = None

        # check that if h has been set, we can't mess up n
        with self.assertRaises(AttributeError):
            self.mesh.shape_cells = [6, 5, 9]

        # can't change dimensionality of a mesh
        with self.assertRaises(AttributeError):
            self.mesh.shape_cells = [4, 5]

    def test_load_mesh_rejects_untrusted_module_or_class(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_module = os.path.join(tmpdir, "bad_module.json")
            with open(bad_module, "w") as fp:
                json.dump(
                    {
                        "__module__": "timeit",
                        "__class__": "timeit",
                        "stmt": "raise AssertionError('must not execute')",
                        "number": 1,
                    },
                    fp,
                )
            with self.assertRaises(ValueError):
                discretize.load_mesh(bad_module)

            bad_class = os.path.join(tmpdir, "bad_class.json")
            with open(bad_class, "w") as fp:
                json.dump(
                    {
                        "__module__": "discretize.utils.io_utils",
                        "__class__": "download",
                    },
                    fp,
                )
            with self.assertRaises(ValueError):
                discretize.load_mesh(bad_class)


class CylTest(unittest.TestCase):
    n = [4, 1, 9]

    def setUp(self):
        self.mesh = discretize.CylindricalMesh(self.n, x0="00C")

    def test_save_load(self):
        print("\nTesting save / load of Cyl Mesh ...")
        mesh0 = self.mesh
        f = mesh0.save()
        mesh1 = discretize.load_mesh(f)
        compare_meshes(self, mesh0, mesh1)
        os.remove(f)

    def test_copy(self):
        print("\nTesting copy of Cyl Mesh ...")
        mesh0 = self.mesh
        mesh1 = mesh0.copy()
        compare_meshes(self, mesh0, mesh1)


"""
class TreeTest(unittest.TestCase):

    def setUp(self):
        M = discretize.TreeMesh([8, 8])

        def refine(cell):
            xyz = cell.center
            dist = ((xyz - [0.25, 0.25])**2).sum()**0.5
            if dist < 0.25:
                return 3
            return 2

        M.refine(refine)
        M.number()

        self.mesh = M

    def test_save_load(self):
        print('\nTesting save / load of Tree Mesh ...')
        mesh0 = self.mesh
        f = mesh0.save()
        mesh1 = discretize.load_mesh(f)
        compare_meshes(self, mesh0, mesh1)
        os.remove(f)

    def test_copy(self):
        print('\nTesting copy of Tree Mesh ...')
        mesh0 = self.mesh
        mesh1 = mesh0.copy()
        compare_meshes(self, mesh0, mesh1)

    def test_base_updates(self):
        with self.assertRaises(Exception):
            self.mesh.shape_cells = None

        # check that if h has been set, we can't mess up n
        with self.assertRaises(Exception):
            self.mesh.shape_cells = [6, 5, 9]
"""


class CurviTest(unittest.TestCase):
    def setUp(self):
        a = np.array([1, 1, 1])
        b = np.array([1, 2])
        c = np.array([1, 4])

        def gridIt(h):
            return [np.cumsum(np.r_[0, x]) for x in h]

        X, Y, Z = discretize.utils.ndgrid(gridIt([a, b, c]), vector=False)
        self.mesh = discretize.CurvilinearMesh([X, Y, Z])

    def test_save_load(self):
        print("\nTesting save / load of Curvi Mesh ...")
        mesh0 = self.mesh
        f = mesh0.save()
        mesh1 = discretize.load_mesh(f)
        compare_meshes(self, mesh0, mesh1)
        os.remove(f)

    def test_copy(self):
        print("\nTesting copy of Curvi Mesh ...")
        mesh0 = self.mesh
        mesh1 = mesh0.copy()
        compare_meshes(self, mesh0, mesh1)

    def test_base_updates(self):
        with self.assertRaises(AttributeError):
            self.mesh.shape_cells = None

        # check that if h has been set, we can't mess up n
        with self.assertRaises(AttributeError):
            self.mesh.shape_cells = [6, 5, 9]


if __name__ == "__main__":
    unittest.main()
