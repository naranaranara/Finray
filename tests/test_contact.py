"""Regression checks for the mesh contact path; run with Python unittest."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finray.contact.mesh import contact_load
from finray.contact.surface import SurfaceMesh, build_surface


class RigidContactTest(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)

    def test_accelerated_queries_and_ray_exits(self):
        generator = torch.Generator().manual_seed(11)
        for spec, starts, travel in [
            (dict(kind="cup", outer_diameter_m=.038, segments=32),
             [[0,.0187,0],[0,-.0186,0]], [[0,-.02,.002],[0,.021,.0005]]),
            (dict(kind="sphere_mesh", radius_m=.0145, rings=16, segments=32),
             [[.001,.013,0],[0,.0135,.0001]], [[.001,.011,.001],[.001,.012,-.002]]),
        ]:
            mesh = build_surface(spec, "cpu")
            arbitrary = SurfaceMesh(mesh.V, mesh.F)
            points = (torch.rand(128, 3, dtype=torch.float64, generator=generator)-.5)*.05
            for cutoff in (None,.002):
                d,n,c = mesh.query(points,cutoff=cutoff)
                rd,rn,rc = arbitrary.query(points,cutoff=cutoff)
                torch.testing.assert_close(d,rd,rtol=0,atol=1e-12)
                torch.testing.assert_close(c,rc,rtol=0,atol=1e-12)
                torch.testing.assert_close(n,rn,rtol=0,atol=1e-10)
            p,u = mesh.V.new_tensor(starts),mesh.V.new_tensor(travel)
            rot = torch.eye(3,dtype=p.dtype)
            normal = u[0]/u[0].norm()
            t,_ = contact_load(mesh,p,u,rot,normal)
            ref,_ = contact_load(arbitrary,p,u,rot,normal)
            torch.testing.assert_close(t,ref,rtol=0,atol=1e-11)
            self.assertGreaterEqual(float(mesh.distance(p+t*u).min()),-1e-12)
            self.assertLess(float(mesh.distance(p+(t-1e-7)*u).min()),0.)

    def test_approached_wall_for_cup_and_imported_mesh(self):
        cup = build_surface(dict(kind="cup", outer_diameter_m=.038, segments=32), "cpu")
        angle = math.pi / 32
        outward = cup.V.new_tensor([0., math.cos(angle), math.sin(angle)])
        rotation = cup.V.new_tensor([[1,0,0], [0,0,-1], [0,1,0]])
        direction = rotation @ outward
        for mesh in (cup, SurfaceMesh(cup.V, cup.F)):
            depth = cup.V.new_tensor([.0009, .0014])
            points = ((.019*math.cos(angle)-depth)[:,None]*direction).requires_grad_()
            gap, normal, closest, changed = mesh.contact_query(points, rotation, -.002*direction, .001)
            self.assertTrue(changed.all())
            torch.testing.assert_close(gap, -depth)
            torch.testing.assert_close(normal, direction.expand_as(normal))
            torch.testing.assert_close((closest-points) @ direction, depth)
            torch.testing.assert_close(torch.autograd.grad(gap.sum(), points)[0], normal)
            # The same point reached from inside the hollow sees the inner wall.
            _, inner, _, changed = mesh.contact_query(points, rotation, .002*direction, .001)
            self.assertFalse(changed.any())
            torch.testing.assert_close(inner, -direction.expand_as(inner))
            # The stroke did not cross a wall: preserve the original closest feature.
            _, _, _, changed = mesh.contact_query(points, rotation, -.0001*direction, .001)
            self.assertFalse(changed.any())

    def test_supported_root_and_zero_load_plateau(self):
        from finray.contact import equilibrium as E
        center = torch.zeros(3, dtype=torch.float64)
        commands = torch.zeros(2,3, dtype=center.dtype)
        target = 8e-6

        class Finger:
            def __init__(self, sign, supported):
                self.sign, self.supported = sign, supported
            def patch(self, c, shape):
                z = c[2]
                live = self.supported and abs(z) < 80e-6
                f = self.sign*.02 + (z-target)*80 if live else z*0
                return E.Patch(torch.arange(1), z.new_ones(1), E.z_shift(f), z.new_tensor(80. if live else 0.))

        pair = [Finger(-1,True),Finger(1,True)]
        old = E.patches_at(pair,center,commands,1.)
        shift, patches, status = E.solve(pair,center,commands,1.,old,center.new_zeros(()))
        self.assertEqual(status,"balanced")
        self.assertAlmostEqual(float(shift),target,places=10)
        self.assertTrue(all(p.geo.norm() > 0 for p in patches))
        for live, residual in ((False,0.), (True,.02+80*target)):
            pair = [Finger(-1,live),Finger(1,False)]
            old = E.patches_at(pair,center,commands,1.)
            shift, _, status = E.solve(pair,center,commands,1.,old,center.new_tensor(residual))
            self.assertNotIn(status,("balanced","boundary"))

    def test_cup_floor_and_wall_face_gaps(self):
        mesh = build_surface(dict(kind="cup",outer_diameter_m=.038,segments=32),"cpu")
        angle = math.pi/32
        n = mesh.V.new_tensor([0,math.cos(angle),math.sin(angle)])
        t = mesh.V.new_tensor([0,-math.sin(angle),math.cos(angle)])
        axis = mesh.V.new_tensor([1,0,0])
        base = (.019*math.cos(angle)-.0001)*n
        triangle = torch.stack((base+.001*axis,base+.0001*t,base-.0001*t))
        faces = torch.stack((triangle,triangle+.02*n))
        r = torch.eye(3,dtype=faces.dtype)
        gaps = mesh.triangle_gaps(faces,r,mesh.V.new_zeros(3),.001)
        self.assertAlmostEqual(float(gaps[0]),-.0001,places=10)
        self.assertTrue(torch.isposinf(gaps[1]))
        required = torch.tensor([False,True])
        gaps = mesh.triangle_gaps(faces,r,mesh.V.new_zeros(3),.001,required)
        self.assertAlmostEqual(float(gaps[1]),.0199,places=10)


if __name__ == "__main__":
    unittest.main()
