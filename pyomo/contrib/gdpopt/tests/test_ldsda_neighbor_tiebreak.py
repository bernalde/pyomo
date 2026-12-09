# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import math
import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    Objective,
    SolverFactory,
    Var,
    maximize,
    minimize,
    value,
)
from pyomo.opt import SolverResults
from pyomo.opt import TerminationCondition as tc
from pyomo.opt.results.container import undefined
from pyomo.gdp import Disjunct, Disjunction


class _StubNeighborSolver(GDP_LDSDA_Solver):
    """Minimal GDP_LDSDA_Solver subclass returning scripted neighbor outcomes."""

    def __init__(self, responses=None, sense=minimize):
        super().__init__()
        self._responses = iter(responses or ())
        self.pyomo_results = SolverResults()
        self.pyomo_results.problem.sense = sense

    def _check_valid_neighbor(self, neighbor):
        return True

    def _solve_GDP_subproblem(self, external_var_value, search_type, config):
        return next(self._responses)


def _make_two_disj_model(initial_x=0.5):
    m = ConcreteModel()
    m.x = Var(bounds=(0, 100), initialize=initial_x)
    m.d1 = Disjunct([1, 2])
    m.d2 = Disjunct([1, 2])
    m.d1[1].c = Constraint(expr=m.x >= 10.0)
    m.d1[2].c = Constraint(expr=m.x >= 10.0)
    m.d2[1].c = Constraint(expr=m.x >= 10.0)
    m.d2[2].c = Constraint(expr=m.x >= 10.0)
    m.disj1 = Disjunction(expr=[m.d1[1], m.d1[2]])
    m.disj2 = Disjunction(expr=[m.d2[1], m.d2[2]])
    m.obj = Objective(expr=m.x, sense=minimize)
    return m


def _solve_with_registered_stub(model, solve_fn, **solve_kwargs):
    solver_name = '_test_ldsda_tiebreak_stub'

    class _StubSubproblemSolver:
        def available(self, exception_flag=True):
            return True

        def solve(self, sub, **kwds):
            return solve_fn(sub, **kwds)

    SolverFactory.register(solver_name)(_StubSubproblemSolver)
    try:
        ldsda = GDP_LDSDA_Solver()
        ldsda.solve(model, minlp_solver=solver_name, **solve_kwargs)
        return ldsda
    finally:
        SolverFactory.unregister(solver_name)


class TestLDSDANeighborTiebreak(unittest.TestCase):
    """Tests for sense-aware, scale-invariant relative tie-breaking in
    GDP_LDSDA_Solver.neighbor_search."""

    def setUp(self):
        self.config = GDP_LDSDA_Solver.CONFIG()

    def _run_neighbor_search(
        self,
        directions,
        responses,
        current_point=(0, 0),
        incumbent=10.0,
        sense=minimize,
        config=None,
    ):
        solver = _StubNeighborSolver(responses=responses, sense=sense)
        solver.current_point = current_point
        if sense == minimize:
            solver.UB = incumbent
        else:
            solver.LB = incumbent
        solver.directions = directions
        locally_opt = solver.neighbor_search(config or self.config)
        return solver, locally_opt

    def test_exact_tie_on_non_improving_second_neighbor_breaks_by_distance(self):
        """When a second neighbor ties the first improving neighbor exactly
        (so _update_bounds returns primal_improved=False), neighbor_search
        still breaks the tie in favor of larger Euclidean distance."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (1, 1)],
            responses=[(True, 4.0), (False, 4.0)],
            current_point=(1, 1),
            incumbent=10.0,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (2, 2))
        self.assertEqual(solver.best_direction, (1, 1))

    def test_noisy_tie_within_relative_tolerance_breaks_by_distance(self):
        """Solver noise within relative bound_tolerance still triggers the
        Euclidean distance tie-breaker even when the farther neighbor is
        slightly higher than the closer neighbor."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (1, 1)],
            responses=[(True, 4.0618816849), (False, 4.0618816851)],
            current_point=(1, 1),
            incumbent=9.8947368421,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (2, 2))
        self.assertEqual(solver.best_direction, (1, 1))

    def test_tie_breaking_is_scale_invariant_for_tiny_and_large_objectives(self):
        """Relative tie-breaking preserves identical decisions when the
        objective is scaled down by 1e-9 or up by 1e+9, in both orders."""
        for scale in (1e-9, 1.0, 1e9):
            # Case A: genuine 10% improvement at (1, 0) must beat (1, 1) in both orders
            for dirs, responses in (
                ([(1, 0), (1, 1)], [(True, 3.6 * scale), (False, 4.0 * scale)]),
                ([(1, 1), (1, 0)], [(True, 4.0 * scale), (True, 3.6 * scale)]),
            ):
                solver_strict, locally_opt = self._run_neighbor_search(
                    directions=dirs, responses=responses, incumbent=10.0 * scale
                )
                self.assertFalse(locally_opt)
                self.assertEqual(solver_strict.current_point, (1, 0))

            # Case B: 5e-10 relative noise at (1, 1) must tie-break to (1, 1)
            solver_tie, locally_opt_tie = self._run_neighbor_search(
                directions=[(1, 0), (1, 1)],
                responses=[(True, 4.0 * scale), (False, 4.0 * (1.0 + 5e-10) * scale)],
                incumbent=10.0 * scale,
            )
            self.assertFalse(locally_opt_tie)
            self.assertEqual(solver_tie.current_point, (1, 1))

    def test_neighbor_tied_with_incumbent_does_not_move(self):
        """A neighbor whose objective merely equals the pre-search incumbent
        does not trigger a move."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (1, 1)],
            responses=[(False, 4.0), (False, 4.0)],
            current_point=(1, 1),
            incumbent=4.0,
        )
        self.assertTrue(locally_opt)
        self.assertEqual(solver.current_point, (1, 1))
        self.assertIsNone(solver.best_direction)

    def test_maximize_neighbor_search_and_tiebreak(self):
        """neighbor_search selects the highest objective and breaks near-ties
        by Euclidean distance under maximize sense."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (0, 1), (1, 1)],
            responses=[(True, 5.0), (True, 8.0), (False, 8.0 * (1.0 - 1e-9))],
            incumbent=1.0,
            sense=maximize,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (1, 1))
        self.assertEqual(solver.best_direction, (1, 1))

    def test_exact_zero_negative_objectives_and_equal_distance_tiebreak(self):
        """Exact 0==0 ties, negative objectives (min and max), and equal-distance
        objective secondary tie-breaking all work consistently."""
        # Exact 0.0 == 0.0 tie prefers farther neighbor
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (1, 1)],
            responses=[(True, 0.0), (False, 0.0)],
            incumbent=5.0,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (1, 1))

        # Negative objectives under minimize: -8.0 beats -5.0, ties -8.0*(1-1e-9)
        solver_neg_min, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (0, 1), (1, 1)],
            responses=[(True, -5.0), (True, -8.0), (False, -8.0 * (1.0 - 1e-9))],
            incumbent=-1.0,
            sense=minimize,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver_neg_min.current_point, (1, 1))

        # Negative objectives under maximize: -5.0 beats -8.0, ties -5.0*(1+1e-9)
        solver_neg_max, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (0, 1), (1, 1)],
            responses=[(True, -8.0), (True, -5.0), (False, -5.0 * (1.0 + 1e-9))],
            incumbent=-10.0,
            sense=maximize,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver_neg_max.current_point, (1, 1))

        # Equal Euclidean distance breaks ties in favor of the better objective
        solver_eq_dist, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (0, 1)],
            responses=[(True, 10.0), (True, 10.0 * (1.0 - 5e-7))],
            incumbent=20.0,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver_eq_dist.current_point, (0, 1))

    def test_strict_improvement_after_tie_updates_best_and_distance(self):
        """After a tie moves best_neighbor to a farther point, a subsequent
        strictly better closer neighbor still wins."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (1, 1), (0, 1)],
            responses=[(True, 5.0), (False, 5.0), (True, 2.0)],
            incumbent=10.0,
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (0, 1))
        self.assertEqual(solver.best_direction, (0, 1))

    def test_large_incumbent_does_not_inflate_neighbor_tie_tolerance(self):
        """A huge pre-search incumbent (1e9) must not inflate tie_tol between
        much smaller improving neighbors (1.0 vs 100.0) in either order."""
        for dirs, responses in (
            ([(1, 0), (1, 1)], [(True, 1.0), (False, 100.0)]),
            ([(1, 1), (1, 0)], [(True, 100.0), (True, 1.0)]),
        ):
            solver, locally_opt = self._run_neighbor_search(
                directions=dirs, responses=responses, incumbent=1e9
            )
            self.assertFalse(locally_opt)
            self.assertEqual(solver.current_point, (1, 0))
            self.assertEqual(solver.best_direction, (1, 0))

    def test_order_independent_and_drift_free_against_staircase_neighbors(self):
        """A staircase of sub-tolerance improving closer neighbors (each step
        4e-6 < rel_tol*10 = 1e-5, cumulative 2e-5 > 1e-5) cannot drift or
        depend on direction evaluation order."""
        base_dirs = [(1, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
        vals = {
            (1, 1, 0): 10.000000,
            (1, 0, 0): 9.999996,
            (-1, 0, 0): 9.999992,
            (0, 1, 0): 9.999988,
            (0, -1, 0): 9.999984,
            (0, 0, 1): 9.999980,
        }
        for dirs in (base_dirs, list(reversed(base_dirs))):
            best_so_far = 20.0
            responses = []
            for d in dirs:
                v = vals[d]
                improved = v < best_so_far
                if improved:
                    best_so_far = v
                responses.append((improved, v))

            solver, locally_opt = self._run_neighbor_search(
                directions=dirs,
                responses=responses,
                current_point=(0, 0, 0),
                incumbent=20.0,
            )
            self.assertFalse(locally_opt)
            self.assertEqual(solver.current_point, (0, 0, 1))
            self.assertEqual(solver.best_direction, (0, 0, 1))

    def test_non_finite_bool_and_undefined_primal_bounds_are_safely_ignored(self):
        """None, NaN, inf, bool, and UndefinedData primal bounds are safely
        ignored without raising TypeError or corrupting tie-breaking."""
        solver, locally_opt = self._run_neighbor_search(
            directions=[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1)],
            responses=[
                (False, None),
                (False, math.nan),
                (False, math.inf),
                (True, True),
                (True, False),
                (True, undefined),
                (True, 5.0),
            ],
            incumbent=float('inf'),
        )
        self.assertFalse(locally_opt)
        self.assertEqual(solver.current_point, (1, -1))

        # _handle_subproblem_result must not raise TypeError on UndefinedData
        res_undef = SolverResults()
        res_undef.solver.termination_condition = tc.optimal
        res_undef.problem.upper_bound = undefined
        cfg_no_log = GDP_LDSDA_Solver.CONFIG()
        cfg_no_log.logger = None
        self.assertFalse(
            solver._handle_subproblem_result(res_undef, None, (0, 0), cfg_no_log, None)
        )
        self.assertIsNone(solver._last_subproblem_primal)

    def test_zero_and_non_finite_bound_tolerance(self):
        """bound_tolerance=0.0 breaks only exact ties, while non-finite
        bound_tolerance values raise a descriptive ValueError."""
        cfg_zero = GDP_LDSDA_Solver.CONFIG()
        cfg_zero.bound_tolerance = 0.0
        solver, _ = self._run_neighbor_search(
            directions=[(1, 0), (1, 1)],
            responses=[(True, 4.0), (False, 4.0 + 1e-12)],
            incumbent=10.0,
            config=cfg_zero,
        )
        self.assertEqual(solver.current_point, (1, 0))

        for bad_tol in (float('nan'), float('inf')):
            cfg_bad = GDP_LDSDA_Solver.CONFIG()
            cfg_bad.bound_tolerance = bad_tol
            with self.assertRaisesRegex(
                ValueError, "bound_tolerance must be a finite non-negative"
            ):
                self._run_neighbor_search(
                    directions=[(1, 0)],
                    responses=[(True, 4.0)],
                    incumbent=10.0,
                    config=cfg_bad,
                )

    def test_unloaded_time_limit_does_not_read_stale_subproblem_obj(self):
        """Both non-improving and improving unloaded maxTimeLimit solves use
        the reported solver bound rather than stale initial variable values."""
        # Case 1: non-improving maxTimeLimit (15.0) after optimal (10.0)
        m1 = _make_two_disj_model(initial_x=0.5)
        calls1 = [0]

        def fake_solve_non_improving(sub, **kwds):
            calls1[0] += 1
            res = SolverResults()
            if calls1[0] == 1:
                sub.x.set_value(20.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 20.0
                return res
            if calls1[0] == 2:
                sub.x.set_value(10.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 10.0
                return res
            res.solver.termination_condition = tc.maxTimeLimit
            res.problem.upper_bound = 15.0
            return res

        solver1 = _solve_with_registered_stub(
            m1,
            fake_solve_non_improving,
            direction_norm='L2',
            disjunction_list=[m1.disj1, m1.disj2],
            starting_point=[1, 1],
            iterlim=2,
        )
        self.assertGreaterEqual(calls1[0], 3)
        self.assertEqual(solver1.current_point, (2, 1))
        self.assertAlmostEqual(value(m1.obj), 10.0, places=5)
        self.assertTrue(value(m1.d1[2].indicator_var))
        self.assertTrue(value(m1.d2[1].indicator_var))

        # Case 2: improving unloaded maxTimeLimit (15.0, stale x=0.5) before
        # strictly better optimal neighbor (10.0) must still pick (1, 2)
        m2 = _make_two_disj_model(initial_x=0.5)
        calls2 = [0]

        def fake_solve_improving(sub, **kwds):
            calls2[0] += 1
            res = SolverResults()
            if calls2[0] == 1:
                sub.x.set_value(20.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 20.0
                return res
            if calls2[0] == 2:
                # Improving maxTimeLimit with unloaded stale sub.x=0.5
                res.solver.termination_condition = tc.maxTimeLimit
                res.problem.upper_bound = 15.0
                return res
            sub.x.set_value(10.0)
            res.solver.termination_condition = tc.optimal
            res.problem.upper_bound = 10.0
            return res

        solver2 = _solve_with_registered_stub(
            m2,
            fake_solve_improving,
            direction_norm='L2',
            disjunction_list=[m2.disj1, m2.disj2],
            starting_point=[1, 1],
            iterlim=2,
        )
        self.assertEqual(calls2[0], 3)
        self.assertEqual(solver2.current_point, (1, 2))
        self.assertEqual(solver2.best_direction, (0, 1))
        self.assertAlmostEqual(value(m2.obj), 10.0, places=5)
        self.assertTrue(value(m2.d1[1].indicator_var))
        self.assertTrue(value(m2.d2[2].indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_end_to_end_exact_tie_and_scaling_invariance_with_glpk(self):
        """End-to-end solve with glpk verifies exact-tie Euclidean tie-breaking
        across objective scales (1e-5, 1.0, 1e+5)."""
        costs = {
            (1, 1): 10.0,
            (1, 2): 10.0,
            (1, 3): 10.0,
            (2, 1): 4.0,
            (2, 2): 4.0,
            (2, 3): 10.0,
            (3, 1): 4.0,
            (3, 2): 10.0,
            (3, 3): 1.0,
        }
        for scale in (1e-5, 1.0, 1e5):
            m = ConcreteModel()
            m.x = Var(bounds=(0, 100.0 * scale))
            m.d1 = Disjunct([1, 2, 3])
            m.d2 = Disjunct([1, 2, 3])
            m.disj1 = Disjunction(expr=[m.d1[1], m.d1[2], m.d1[3]])
            m.disj2 = Disjunction(expr=[m.d2[1], m.d2[2], m.d2[3]])
            m.table = Constraint(
                [1, 2, 3],
                [1, 2, 3],
                rule=lambda mod, i, j: mod.x
                >= costs[i, j]
                * scale
                * (mod.d1[i].binary_indicator_var + mod.d2[j].binary_indicator_var - 1),
            )
            m.obj = Objective(expr=m.x, sense=minimize)

            SolverFactory('gdpopt.ldsda').solve(
                m,
                direction_norm='Linf',
                minlp_solver='glpk',
                disjunction_list=[m.disj1, m.disj2],
                starting_point=[1, 1],
                iterlim=2,
            )
            self.assertAlmostEqual(value(m.obj) / scale, 1.0, places=4)
            self.assertTrue(value(m.d1[3].indicator_var))
            self.assertTrue(value(m.d2[3].indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_end_to_end_maximize_tiebreak_with_glpk(self):
        """End-to-end maximize solve with glpk breaks exact neighbor ties in
        favor of larger Euclidean distance."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 20))
        m.d1 = Disjunct([1, 2, 3])
        m.d2 = Disjunct([1, 2, 3])
        m.disj1 = Disjunction(expr=[m.d1[1], m.d1[2], m.d1[3]])
        m.disj2 = Disjunction(expr=[m.d2[1], m.d2[2], m.d2[3]])
        profits = {
            (1, 1): 1.0,
            (1, 2): 1.0,
            (1, 3): 1.0,
            (2, 1): 5.0,
            (2, 2): 5.0,
            (2, 3): 1.0,
            (3, 1): 5.0,
            (3, 2): 1.0,
            (3, 3): 9.0,
        }
        m.table = Constraint(
            [1, 2, 3],
            [1, 2, 3],
            rule=lambda mod, i, j: mod.x
            <= profits[i, j]
            + 20.0
            * (2 - mod.d1[i].binary_indicator_var - mod.d2[j].binary_indicator_var),
        )
        m.obj = Objective(expr=m.x, sense=maximize)

        SolverFactory('gdpopt.ldsda').solve(
            m,
            direction_norm='Linf',
            minlp_solver='glpk',
            disjunction_list=[m.disj1, m.disj2],
            starting_point=[1, 1],
            iterlim=2,
        )
        self.assertAlmostEqual(value(m.obj), 9.0, places=4)
        self.assertTrue(value(m.d1[3].indicator_var))
        self.assertTrue(value(m.d2[3].indicator_var))


if __name__ == '__main__':
    unittest.main()
