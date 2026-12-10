# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import pyomo.common.unittest as unittest
from pyomo.common.errors import ApplicationError
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver
from pyomo.environ import (
    Binary,
    ConcreteModel,
    Constraint,
    Integers,
    Objective,
    RangeSet,
    SolverFactory,
    Suffix,
    Var,
    inequality,
    maximize,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, SolverStatus
from pyomo.opt import TerminationCondition as tc


def _solve_with_registered_stub(model, solve_fn, **solve_kwargs):
    solver_name = '_test_ldsda_warm_start_stub'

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


class TestLDSDAWarmStart(unittest.TestCase):
    """Mock-free tests for incumbent continuous warm-starting and cold-start
    retry in GDPopt LDSDA."""

    def test_warm_start_clamps_continuous_vars_skips_integers_and_retries_cold(self):
        """Nonlinear subproblems warm-start active continuous variables clamped
        to bounds, leave integer variables untouched, and restore the exact
        initial variable values on cold-start retry after infeasible or
        ApplicationError/ValueError warm-start failure."""
        for failure_mode in (
            'infeasible',
            'application_error',
            'value_error',
            'max_iter_inf_bound',
        ):
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10), initialize=3.0)
            m.k = Var(domain=Integers, bounds=(0, 10), initialize=1)
            m.d1 = Disjunct()
            m.d1.c = Constraint(expr=m.x >= 8.0)
            m.d2 = Disjunct()
            m.d2.c = Constraint(expr=m.x <= 4.0)
            m.disj = Disjunction(expr=[m.d1, m.d2])
            m.obj = Objective(expr=m.x**2 + m.k, sense=minimize)

            seen_inits = []

            def fake_solve(sub, **kwds):
                seen_inits.append((value(sub.x), value(sub.k)))
                res = SolverResults()
                if len(seen_inits) == 1:
                    sub.x.set_value(8.0)
                    sub.k.set_value(5)
                    res.solver.termination_condition = tc.optimal
                    res.problem.upper_bound = 69.0
                    return res
                if len(seen_inits) == 2:
                    # Mutate sub.x to a bad iterate before failing so we also
                    # verify the snapshot restore resets it cleanly to 3.0.
                    sub.x.set_value(9.5)
                    if failure_mode == 'infeasible':
                        res.solver.termination_condition = tc.infeasible
                        return res
                    if failure_mode == 'application_error':
                        raise ApplicationError("warm-start solver failure")
                    if failure_mode == 'value_error':
                        raise ValueError("warm-start solver status error")
                    res.solver.termination_condition = tc.maxIterations
                    res.problem.upper_bound = float('inf')
                    return res
                sub.x.set_value(1.0)
                sub.k.set_value(1)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 2.0
                return res

            _solve_with_registered_stub(
                m, fake_solve, disjunction_list=[m.disj], starting_point=[1]
            )

            # Call 1: user init (3.0, 1)
            # Call 2: warm start clamped x=8.0 -> 4.0 (d2 upper bound!), integer k=1
            # Call 3: cold-start retry restores exact user init (3.0, 1)
            self.assertEqual(seen_inits, [(3.0, 1), (4.0, 1), (3.0, 1)], failure_mode)
            self.assertAlmostEqual(value(m.obj), 2.0, places=5)
            self.assertTrue(value(m.d2.indicator_var))

    def test_max_iterations_with_infeasible_iterate_triggers_cold_retry(self):
        """A warm-started solve hitting maxIterations with a finite reported
        bound but an infeasible loaded iterate still triggers cold-start retry."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=7.5)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        seen_x = []

        def fake_solve(sub, **kwds):
            seen_x.append(value(sub.x))
            res = SolverResults()
            if len(seen_x) == 1:
                sub.x.set_value(5.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 25.0
                return res
            if len(seen_x) == 2:
                # Finite upper_bound but violates d2.c (x >= 2.0)
                sub.x.set_value(0.5)
                res.solver.termination_condition = tc.maxIterations
                res.problem.upper_bound = 0.25
                return res
            sub.x.set_value(2.0)
            res.solver.termination_condition = tc.optimal
            res.problem.upper_bound = 4.0
            return res

        _solve_with_registered_stub(
            m, fake_solve, disjunction_list=[m.disj], starting_point=[1]
        )

        self.assertEqual(seen_x, [7.5, 5.0, 7.5])
        self.assertAlmostEqual(value(m.obj), 4.0, places=5)
        self.assertTrue(value(m.d2.indicator_var))

    def test_unexpected_type_error_not_swallowed_even_at_time_limit(self):
        """Non-solver programming errors (e.g. TypeError on bad solver kwargs)
        propagate immediately instead of being swallowed by warm-start retry."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=7.5)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        calls = [0]
        solver_holder = []

        def fake_solve(sub, **kwds):
            calls[0] += 1
            if calls[0] == 1:
                sub.x.set_value(5.0)
                res = SolverResults()
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 25.0
                return res
            # Simulate time_limit expiring during the warm-started solve
            solver_holder[0].timing.main_timer_start_time -= 20.0
            raise TypeError("unexpected keyword argument 'typo_opt'")

        solver_name = '_test_ldsda_warm_start_typeerr_stub'

        class _Stub:
            def available(self, exception_flag=True):
                return True

            def solve(self, sub, **kwds):
                return fake_solve(sub, **kwds)

        SolverFactory.register(solver_name)(_Stub)
        try:
            ldsda = GDP_LDSDA_Solver()
            solver_holder.append(ldsda)
            with self.assertRaisesRegex(TypeError, "typo_opt"):
                ldsda.solve(
                    m,
                    minlp_solver=solver_name,
                    disjunction_list=[m.disj],
                    starting_point=[1],
                    time_limit=10.0,
                )
        finally:
            SolverFactory.unregister(solver_name)
        self.assertEqual(calls[0], 2)

    def test_warm_start_opt_out_and_inactive_disjunct_var_filtering(self):
        """warm_start_subproblems=False preserves user initialization, and
        _compute_warm_start_updates ignores variables absent from active
        constraints and objectives."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=7.5)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        seen_x = []

        def fake_solve(sub, **kwds):
            seen_x.append(value(sub.x))
            res = SolverResults()
            val = 5.0 if len(seen_x) == 1 else 2.0
            sub.x.set_value(val)
            res.solver.termination_condition = tc.optimal
            res.problem.upper_bound = val**2
            return res

        _solve_with_registered_stub(
            m,
            fake_solve,
            disjunction_list=[m.disj],
            starting_point=[1],
            warm_start_subproblems=False,
        )
        # Never warm-started: both calls saw original user init 7.5
        self.assertEqual(seen_x, [7.5, 7.5])

        # Verify _compute_warm_start_updates ignores inactive-only variables
        m2 = ConcreteModel()
        m2.x = Var(bounds=(0, 10), initialize=2.0)
        m2.unused = Var(bounds=(0, 10), initialize=1.0)
        m2.c = Constraint(expr=m2.x >= 1.0)
        m2.obj = Objective(expr=m2.x**2, sense=minimize)
        m2.util = Disjunct()
        m2.util.algebraic_variable_list = [m2.x, m2.unused]

        solver = GDP_LDSDA_Solver()
        solver.original_util_block = m2.util
        solver.incumbent_continuous_soln = [2.0, 9.0]
        self.assertEqual(solver._compute_warm_start_updates(m2), [])

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_infeasible_linear_subproblem_is_not_solved_twice_with_glpk(self):
        """Pure linear subproblems skip continuous warm-starting so an
        infeasible LP neighbor is solved only once by glpk."""
        m = ConcreteModel()
        m.x = Var(bounds=(-10, 10), initialize=1.0)
        m.y = Var(bounds=(-10, 10), initialize=1.0)
        m.z = Var(bounds=(-10, 10), initialize=1.0)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x + m.y + m.z >= 4.0)
        m.d2 = Disjunct()
        # LP-infeasible on [-10, 10]^3 yet invisible to FBBT box propagation
        m.d2.c1 = Constraint(expr=m.x + m.y + m.z >= 1.0)
        m.d2.c2 = Constraint(expr=m.x + m.y + m.z <= -1.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x + m.y + m.z, sense=minimize)

        glpk = SolverFactory('glpk')
        calls = [0]

        def counting_glpk(sub, **kwds):
            calls[0] += 1
            return glpk.solve(sub, **kwds)

        _solve_with_registered_stub(
            m, counting_glpk, disjunction_list=[m.disj], starting_point=[1]
        )
        # Exactly 2 solves: initial d1 + neighbor d2 (no redundant cold retry!)
        self.assertEqual(calls[0], 2)
        self.assertAlmostEqual(value(m.obj), 4.0, places=5)

    def test_build_minlp_args_does_not_mutate_caller_add_options(self):
        """_build_minlp_args returns a fresh add_options list without mutating
        config.minlp_solver_args."""
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        orig_opts = ['option optcr=0;']
        config.minlp_solver = 'gams'
        config.minlp_solver_args = {'add_options': orig_opts}
        config.time_limit = 30.0

        args1 = solver._build_minlp_args(config)
        args2 = solver._build_minlp_args(config)

        self.assertEqual(orig_opts, ['option optcr=0;'])
        self.assertEqual(len(args1['add_options']), 2)
        self.assertEqual(len(args2['add_options']), 2)

    @unittest.skipUnless(
        SolverFactory('ipopt').available(False), "ipopt solver not available"
    )
    def test_live_ipopt_nonlinear_gdp_receives_incumbent_warm_start(self):
        """End-to-end nonlinear GDP solve with live ipopt passes the incumbent
        continuous solution as the neighbor's initial value."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=9.0)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        ipopt = SolverFactory('ipopt')
        seen_initial_x = []

        def wrapping_ipopt(sub, **kwds):
            seen_initial_x.append(value(sub.x))
            res = ipopt.solve(sub, **kwds)
            if res.solver.termination_condition in (tc.optimal, tc.locallyOptimal):
                obj = next(sub.component_data_objects(Objective, active=True))
                res.problem.upper_bound = value(obj)
            return res

        _solve_with_registered_stub(
            m, wrapping_ipopt, disjunction_list=[m.disj], starting_point=[1]
        )
        # First solve starts at user init 9.0 (converges to 5.0);
        # second solve is warm-started at incumbent 5.0 (converges to 2.0).
        self.assertEqual(len(seen_initial_x), 2)
        self.assertAlmostEqual(seen_initial_x[0], 9.0, places=4)
        self.assertAlmostEqual(seen_initial_x[1], 5.0, places=4)
        self.assertAlmostEqual(value(m.obj), 4.0, places=4)
        self.assertTrue(value(m.d2.indicator_var))

    def test_cold_retry_restores_suffixes_and_skips_retry_at_time_limit(self):
        """Cold-start retry restores Suffix state polluted by a failed warm
        start, and skips the retry cleanly if config.time_limit has elapsed."""
        # 1. Suffix restoration on cold retry
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=7.5)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)
        m.dual = Suffix(direction=Suffix.IMPORT_EXPORT)
        m.dual[m.d1.c] = 1.25
        m.ipopt_zL_out = Suffix(direction=Suffix.IMPORT)

        seen_suffixes = []

        def suffix_solve(sub, **kwds):
            seen_suffixes.append((sub.dual.get(sub.d1.c), len(sub.ipopt_zL_out)))
            res = SolverResults()
            if len(seen_suffixes) == 1:
                sub.x.set_value(5.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 25.0
                return res
            if len(seen_suffixes) == 2:
                # Pollute both suffixes during the failed warm-started solve
                sub.dual[sub.d1.c] = -99999.0
                sub.ipopt_zL_out[sub.x] = 42.0
                res.solver.termination_condition = tc.infeasible
                return res
            sub.x.set_value(2.0)
            res.solver.termination_condition = tc.optimal
            res.problem.upper_bound = 4.0
            return res

        _solve_with_registered_stub(
            m, suffix_solve, disjunction_list=[m.disj], starting_point=[1]
        )
        # Call 3 (cold retry) must observe restored original suffixes
        self.assertEqual(seen_suffixes, [(1.25, 0), (1.25, 0), (1.25, 0)])
        self.assertAlmostEqual(value(m.obj), 4.0, places=5)

        # 2. Elapsed time_limit after failed warm start skips cold retry
        m_tl = ConcreteModel()
        m_tl.x = Var(bounds=(0, 10), initialize=7.5)
        m_tl.d1 = Disjunct()
        m_tl.d1.c = Constraint(expr=m_tl.x >= 5.0)
        m_tl.d2 = Disjunct()
        m_tl.d2.c = Constraint(expr=m_tl.x >= 2.0)
        m_tl.disj = Disjunction(expr=[m_tl.d1, m_tl.d2])
        m_tl.obj = Objective(expr=m_tl.x**2, sense=minimize)

        tl_calls = [0]
        holder = []

        def tl_solve(sub, **kwds):
            tl_calls[0] += 1
            res = SolverResults()
            if tl_calls[0] == 1:
                sub.x.set_value(5.0)
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 25.0
                return res
            holder[0].timing.main_timer_start_time -= 20.0
            res.solver.termination_condition = tc.infeasible
            return res

        solver_name = '_test_ldsda_warm_start_tl_skip'

        class _TLStub:
            def available(self, exception_flag=True):
                return True

            def solve(self, sub, **kwds):
                return tl_solve(sub, **kwds)

        SolverFactory.register(solver_name)(_TLStub)
        try:
            ldsda = GDP_LDSDA_Solver()
            holder.append(ldsda)
            ldsda.solve(
                m_tl,
                minlp_solver=solver_name,
                disjunction_list=[m_tl.disj],
                starting_point=[1],
                time_limit=10.0,
            )
        finally:
            SolverFactory.unregister(solver_name)
        self.assertEqual(tl_calls[0], 2)
        self.assertEqual(
            ldsda.pyomo_results.solver.termination_condition, tc.maxTimeLimit
        )

    def test_usability_check_handles_binary_bool_scaled_bounds_degraded_optimal_and_maximize(
        self,
    ):
        """_has_usable_subproblem_solution accepts Binary Python bool, scaled
        variable bound tolerances, explicit +/-inf constraint bounds, and
        feasible degraded/maximize exits, while rejecting degraded infeasible
        optimal exits and RangeSet domain violations."""
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize

        # 1. Binary Python bool + scaled bound tolerance (ub=100, val=100+9e-7)
        #    + explicit -inf constraint lower bound -> usable (no spurious retry)
        m = ConcreteModel()
        m.x = Var(bounds=(0.0, 100.0))
        m.x.set_value(100.0 + 9e-7, skip_validation=True)
        m.b = Var(domain=Binary)
        m.b.fix(True)
        m.c = Constraint(expr=inequality(float('-inf'), m.x + m.b, 102.0))
        m.obj = Objective(expr=m.x**2, sense=minimize)
        res_feas = SolverResults()
        res_feas.solver.termination_condition = tc.maxIterations
        res_feas.problem.upper_bound = 10000.0
        self.assertTrue(solver._has_usable_subproblem_solution(res_feas, m, config))

        # 2. Degraded optimal exits ("Solved To Acceptable Level",
        #    SolverStatus.warning, square problem) with infeasible iterate -> False
        m_infeas = ConcreteModel()
        m_infeas.x = Var(bounds=(0.0, 10.0), initialize=1.0)
        m_infeas.c = Constraint(expr=m_infeas.x >= 5.0)
        m_infeas.obj = Objective(expr=m_infeas.x**2, sense=minimize)

        for status, msg in (
            (SolverStatus.ok, "Ipopt 3.14: Solved To Acceptable Level."),
            (SolverStatus.ok, "Ipopt: Found feasible point for square problem."),
            (SolverStatus.warning, "AMPL code 100 warning"),
        ):
            res_deg = SolverResults()
            res_deg.solver.termination_condition = tc.optimal
            res_deg.solver.status = status
            res_deg.solver.message = msg
            res_deg.problem.upper_bound = 1.0
            self.assertFalse(
                solver._has_usable_subproblem_solution(res_deg, m_infeas, config)
            )

        # Same degraded message with feasible iterate -> True
        m_infeas.x.set_value(5.0)
        res_deg_ok = SolverResults()
        res_deg_ok.solver.termination_condition = tc.optimal
        res_deg_ok.solver.status = SolverStatus.ok
        res_deg_ok.solver.message = "Ipopt 3.14: Solved To Acceptable Level."
        res_deg_ok.problem.upper_bound = 25.0
        self.assertTrue(
            solver._has_usable_subproblem_solution(res_deg_ok, m_infeas, config)
        )

        # 3. Discrete RangeSet(0, 10, 2) violation rejected on degraded exit
        m_step = ConcreteModel()
        m_step.k = Var(domain=RangeSet(0, 10, 2))
        m_step.k.set_value(1.5, skip_validation=True)
        m_step.obj = Objective(expr=m_step.k**2, sense=minimize)
        res_step = SolverResults()
        res_step.solver.termination_condition = tc.feasible
        res_step.problem.upper_bound = 2.25
        self.assertFalse(
            solver._has_usable_subproblem_solution(res_step, m_step, config)
        )

        # 4. Maximize sense reads problem.lower_bound
        solver.pyomo_results.problem.sense = maximize
        m_max = ConcreteModel()
        m_max.x = Var(bounds=(0.0, 10.0), initialize=4.0)
        m_max.c = Constraint(expr=m_max.x <= 5.0)
        m_max.obj = Objective(expr=m_max.x**2, sense=maximize)
        res_max = SolverResults()
        res_max.solver.termination_condition = tc.maxIterations
        res_max.problem.lower_bound = 16.0
        self.assertTrue(solver._has_usable_subproblem_solution(res_max, m_max, config))
        res_max.problem.lower_bound = float('-inf')
        self.assertFalse(solver._has_usable_subproblem_solution(res_max, m_max, config))


if __name__ == '__main__':
    unittest.main()
