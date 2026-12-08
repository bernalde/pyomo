# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for GDPopt LBB subproblem feasibility guards and B&B bound hardening."""

import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.branch_and_bound import GDP_LBB_Solver
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_util_block,
)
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
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, SolverStatus
from pyomo.opt import TerminationCondition as tc

ipopt_available = SolverFactory('ipopt').available(exception_flag=False)
_UNSET = object()


def _make_results(
    term_cond, status=SolverStatus.ok, lower_bound=_UNSET, upper_bound=_UNSET, msg=None
):
    res = SolverResults()
    res.solver.termination_condition = term_cond
    res.solver.status = status
    if msg is not None:
        res.solver.message = msg
    if lower_bound is not _UNSET:
        res.problem.lower_bound = lower_bound
    if upper_bound is not _UNSET:
        res.problem.upper_bound = upper_bound
    return res


class TestGDPoptLBBFeasibilityGuard(unittest.TestCase):
    @unittest.skipUnless(
        ipopt_available and SolverFactory('glpk').available(exception_flag=False),
        'Ipopt and GLPK not available',
    )
    def test_lbb_rejects_live_ipopt_acceptable_level_infeasible_leaf(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=1.0)
        m.y = Var(bounds=(0, 10), initialize=1.0)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        # d1 is infeasible (x^2+y^2<=2 implies x+y<=2, contradicting x+y>=2.005)
        m.d1.c1 = Constraint(expr=m.x**2 + m.y**2 <= 2.0)
        m.d1.c2 = Constraint(expr=m.x + m.y >= 2.005)
        # d2 is feasible with optimal x=5.0
        m.d2.c1 = Constraint(expr=m.x >= 5.0)
        m.d2.c2 = Constraint(expr=m.y >= 0.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x)

        ipopt_opts = {
            'options': {
                'OF_acceptable_iter': 1,
                'acceptable_tol': 1e2,
                'acceptable_dual_inf_tol': 1e10,
                'acceptable_compl_inf_tol': 1e2,
            }
        }
        res = SolverFactory('gdpopt.lbb').solve(
            m,
            minlp_solver='glpk',
            relaxed_nlp_solver='ipopt',
            relaxed_nlp_solver_args=ipopt_opts,
        )
        self.assertEqual(res.solver.termination_condition, tc.feasible)
        self.assertEqual(res.problem.lower_bound, float('-inf'))
        self.assertAlmostEqual(res.problem.upper_bound, value(m.x), places=4)
        self.assertGreaterEqual(value(m.x), 5.0 - 1e-5)
        self.assertGreaterEqual(value(m.y), -1e-5)
        self.assertTrue(value(m.d2.indicator_var))
        self.assertFalse(value(m.d1.indicator_var))

    def test_lbb_guard_handles_internal_node_all_unsolved_and_local_screening(self):
        # 1. All leaves returning infeasible acceptable-level exit -> noSolution
        all_bad_solver = '_gdpopt_test_lbb_all_bad'

        class _AllBadSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                model.x.set_value(0.0)  # violates x >= 5 and x >= 6
                return _make_results(
                    tc.optimal,
                    status=SolverStatus.ok,
                    lower_bound=0.0,
                    upper_bound=0.0,
                    msg='Ipopt 3.14.16: Solved To Acceptable Level.',
                )

        SolverFactory.register(all_bad_solver)(_AllBadSolver)
        try:
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10), initialize=7.0)
            m.d1 = Disjunct()
            m.d2 = Disjunct()
            m.d1.c = Constraint(expr=m.x**2 >= 25.0)
            m.d2.c = Constraint(expr=m.x**2 >= 36.0)
            m.disj = Disjunction(expr=[m.d1, m.d2])
            m.obj = Objective(expr=m.x)

            res = SolverFactory('gdpopt.lbb').solve(
                m, minlp_solver=all_bad_solver, relaxed_nlp_solver=all_bad_solver
            )
            self.assertEqual(res.solver.termination_condition, tc.noSolution)
            self.assertEqual(res.problem.lower_bound, float('-inf'))
            self.assertEqual(res.problem.upper_bound, float('inf'))
            # Original model variable value must not be overwritten with 0.0
            self.assertAlmostEqual(value(m.x), 7.0)

            # 2. Internal node (is_leaf=False) returns (-inf, inf) so LBB still
            #    branches instead of falsely pruning valid children.
            m_int = ConcreteModel()
            m_int.x = Var(bounds=(0, 10), initialize=7.0)
            m_int.c = Constraint(expr=m_int.x >= 5.0)
            m_int.obj = Objective(expr=m_int.x)
            lbb = GDP_LBB_Solver()
            lbb.pyomo_results = SolverResults()
            lbb.pyomo_results.problem.sense = minimize
            lbb.original_util_block = add_util_block(m_int)
            add_algebraic_variable_list(lbb.original_util_block)
            cfg = lbb.CONFIG()
            cfg.minlp_solver = all_bad_solver
            cfg.local_minlp_solver = all_bad_solver

            lb, ub = lbb._solve_rnGDP_subproblem(m_int, cfg, is_leaf=False)
            self.assertEqual(lb, float('-inf'))
            self.assertEqual(ub, float('inf'))
            self.assertAlmostEqual(value(m_int.x), 7.0)

            # 3. Local screening rejects infeasible acceptable-level exit
            lb_loc, ub_loc = lbb._solve_local_rnGDP_subproblem(m_int, cfg)
            self.assertEqual(lb_loc, float('-inf'))
            self.assertEqual(ub_loc, float('inf'))
            self.assertAlmostEqual(value(m_int.x), 7.0)
        finally:
            SolverFactory.unregister(all_bad_solver)

        # 4. Local screening accepts verified-feasible maxIterations exit
        feas_limit_solver = '_gdpopt_test_lbb_feas_limit'

        class _FeasLimitSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                model.x.set_value(6.0)
                return _make_results(tc.maxIterations, lower_bound=5.0, upper_bound=6.0)

        SolverFactory.register(feas_limit_solver)(_FeasLimitSolver)
        try:
            m_ok = ConcreteModel()
            m_ok.x = Var(bounds=(0, 10), initialize=7.0)
            m_ok.c = Constraint(expr=m_ok.x >= 5.0)
            m_ok.obj = Objective(expr=m_ok.x)
            lbb = GDP_LBB_Solver()
            lbb.pyomo_results = SolverResults()
            lbb.pyomo_results.problem.sense = minimize
            lbb.original_util_block = add_util_block(m_ok)
            add_algebraic_variable_list(lbb.original_util_block)
            cfg = lbb.CONFIG()
            cfg.local_minlp_solver = feas_limit_solver

            lb_loc, ub_loc = lbb._solve_local_rnGDP_subproblem(m_ok, cfg)
            self.assertEqual(lb_loc, float('-inf'))
            self.assertAlmostEqual(ub_loc, 6.0)
            self.assertAlmostEqual(value(m_ok.x), 6.0)
        finally:
            SolverFactory.unregister(feas_limit_solver)

    def test_lbb_unclosed_limit_leaf_does_not_preempt_optimal_leaf(self):
        # Suboptimal tc.maxIterations leaf (lb=0, ub=8) must not jump ahead of
        # an optimal leaf (lb=5, ub=5) in the LBB min-heap or report optimal.
        stub_name = '_gdpopt_test_lbb_limit_vs_opt'

        class _LimitVsOptSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                d1_fixed_true = model.d1.indicator_var.fixed and bool(
                    value(model.d1.indicator_var)
                )
                d2_fixed_true = model.d2.indicator_var.fixed and bool(
                    value(model.d2.indicator_var)
                )
                if d1_fixed_true:
                    model.x.set_value(5.0)
                    return _make_results(
                        tc.optimal,
                        status=SolverStatus.ok,
                        lower_bound=5.0,
                        upper_bound=5.0,
                    )
                if d2_fixed_true:
                    model.x.set_value(8.0)
                    return _make_results(
                        tc.maxIterations,
                        status=SolverStatus.ok,
                        lower_bound=0.0,
                        upper_bound=8.0,
                    )
                # Root relaxation
                model.x.set_value(0.0)
                return _make_results(
                    tc.optimal, status=SolverStatus.ok, lower_bound=0.0, upper_bound=8.0
                )

        SolverFactory.register(stub_name)(_LimitVsOptSolver)
        try:
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10), initialize=1.0)
            m.d1 = Disjunct()
            m.d2 = Disjunct()
            m.d1.c = Constraint(expr=m.x**2 >= 25.0)
            m.d2.c = Constraint(expr=m.x**2 >= 36.0)
            m.disj = Disjunction(expr=[m.d1, m.d2])
            m.obj = Objective(expr=m.x)

            res = SolverFactory('gdpopt.lbb').solve(
                m, minlp_solver=stub_name, relaxed_nlp_solver=stub_name
            )
            self.assertEqual(res.solver.termination_condition, tc.feasible)
            self.assertEqual(res.problem.lower_bound, float('-inf'))
            self.assertAlmostEqual(res.problem.upper_bound, 5.0)
            self.assertAlmostEqual(value(m.x), 5.0)
            self.assertTrue(value(m.d1.indicator_var))
            self.assertFalse(value(m.d2.indicator_var))
        finally:
            SolverFactory.unregister(stub_name)

        if ipopt_available and SolverFactory('glpk').available(exception_flag=False):
            # Live IPOPT max_iter=1 on leaf d1 (feasible x>5, bounds=(-inf,+inf))
            # must not preempt leaf d2 (optimal x=4.0).
            m2 = ConcreteModel()
            m2.x = Var(bounds=(0, 10), initialize=6.0)
            m2.d1 = Disjunct()
            m2.d2 = Disjunct()
            m2.d1.c = Constraint(expr=m2.x >= 5.0)
            m2.d2.c = Constraint(expr=m2.x**2 >= 16.0)
            m2.disj = Disjunction(expr=[m2.d1, m2.d2])
            m2.obj = Objective(expr=m2.x)

            res2 = SolverFactory('gdpopt.lbb').solve(
                m2,
                minlp_solver='glpk',
                relaxed_nlp_solver='ipopt',
                relaxed_nlp_solver_args={'options': {'max_iter': 1}},
            )
            self.assertEqual(res2.solver.termination_condition, tc.feasible)
            self.assertEqual(res2.problem.lower_bound, float('-inf'))
            self.assertLess(res2.problem.upper_bound, 5.0)
            self.assertAlmostEqual(res2.problem.upper_bound, value(m2.x), places=4)
            self.assertTrue(value(m2.d2.indicator_var))

    def test_lbb_maximize_none_bounds_error_status_and_unsolved_timelimit(self):
        # 1. Maximize with explicit None bounds on feasible limit leaf + rejected leaf
        max_stub = '_gdpopt_test_lbb_max_none_bounds'

        class _MaxNoneBoundsSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                d1_true = model.d1.indicator_var.fixed and bool(
                    value(model.d1.indicator_var)
                )
                d2_true = model.d2.indicator_var.fixed and bool(
                    value(model.d2.indicator_var)
                )
                if d1_true:
                    # Violates x <= 4 -> rejected acceptable-level leaf
                    model.x.set_value(9.0)
                    return _make_results(
                        tc.optimal,
                        status=SolverStatus.ok,
                        lower_bound=None,
                        upper_bound=None,
                        msg='Ipopt 3.14.16: Solved To Acceptable Level.',
                    )
                if d2_true:
                    # Feasible x=4.0 with explicit None bounds on maxIterations
                    model.x.set_value(4.0)
                    return _make_results(
                        tc.maxIterations,
                        status=SolverStatus.ok,
                        lower_bound=None,
                        upper_bound=None,
                    )
                model.x.set_value(10.0)
                return _make_results(
                    tc.optimal,
                    status=SolverStatus.ok,
                    lower_bound=None,
                    upper_bound=None,
                )

        SolverFactory.register(max_stub)(_MaxNoneBoundsSolver)
        try:
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10), initialize=3.0)
            m.d1 = Disjunct()
            m.d2 = Disjunct()
            m.d1.c = Constraint(expr=m.x**2 <= 16.0)
            m.d2.c = Constraint(expr=m.x**2 <= 25.0)
            m.disj = Disjunction(expr=[m.d1, m.d2])
            m.obj = Objective(expr=m.x, sense=maximize)

            res = SolverFactory('gdpopt.lbb').solve(
                m, minlp_solver=max_stub, relaxed_nlp_solver=max_stub
            )
            self.assertEqual(res.solver.termination_condition, tc.feasible)
            self.assertAlmostEqual(res.problem.lower_bound, 4.0)
            self.assertEqual(res.problem.upper_bound, float('inf'))
            self.assertAlmostEqual(value(m.x), 4.0)
            self.assertTrue(value(m.d2.indicator_var))
        finally:
            SolverFactory.unregister(max_stub)

        # 2. Maximize all-unsolved with SolverStatus.error -> noSolution
        err_stub = '_gdpopt_test_lbb_error_status'

        class _ErrorStatusSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                # Even though x=3.0 is feasible, status=error must be rejected
                model.x.set_value(3.0)
                return _make_results(
                    tc.optimal,
                    status=SolverStatus.error,
                    lower_bound=3.0,
                    upper_bound=3.0,
                )

        SolverFactory.register(err_stub)(_ErrorStatusSolver)
        try:
            m_err = ConcreteModel()
            m_err.x = Var(bounds=(0, 10), initialize=2.0)
            m_err.d1 = Disjunct()
            m_err.d2 = Disjunct()
            m_err.d1.c = Constraint(expr=m_err.x**2 <= 16.0)
            m_err.d2.c = Constraint(expr=m_err.x**2 <= 25.0)
            m_err.disj = Disjunction(expr=[m_err.d1, m_err.d2])
            m_err.obj = Objective(expr=m_err.x, sense=maximize)

            res_err = SolverFactory('gdpopt.lbb').solve(
                m_err, minlp_solver=err_stub, relaxed_nlp_solver=err_stub
            )
            self.assertEqual(res_err.solver.termination_condition, tc.noSolution)
            self.assertEqual(res_err.problem.lower_bound, float('-inf'))
            self.assertEqual(res_err.problem.upper_bound, float('inf'))
            self.assertAlmostEqual(value(m_err.x), 2.0)

            # Local screening also rejects SolverStatus.error
            m_loc = ConcreteModel()
            m_loc.x = Var(bounds=(0, 10), initialize=2.0)
            m_loc.c = Constraint(expr=m_loc.x <= 5.0)
            m_loc.obj = Objective(expr=m_loc.x)
            lbb = GDP_LBB_Solver()
            lbb.pyomo_results = SolverResults()
            lbb.pyomo_results.problem.sense = minimize
            lbb.original_util_block = add_util_block(m_loc)
            add_algebraic_variable_list(lbb.original_util_block)
            cfg = lbb.CONFIG()
            cfg.local_minlp_solver = err_stub
            lb_loc, ub_loc = lbb._solve_local_rnGDP_subproblem(m_loc, cfg)
            self.assertEqual(lb_loc, float('-inf'))
            self.assertEqual(ub_loc, float('inf'))
            self.assertAlmostEqual(value(m_loc.x), 2.0)
        finally:
            SolverFactory.unregister(err_stub)

        # 3. reached_time_limit after an unsolved leaf must relax dual bound to -inf
        tl_stub = '_gdpopt_test_lbb_timelimit_after_unsolved'

        class _TimeLimitAfterUnsolvedSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                d1_true = model.d1.indicator_var.fixed and bool(
                    value(model.d1.indicator_var)
                )
                if d1_true:
                    model.x.set_value(0.0)  # infeasible for x^2 >= 25
                    return _make_results(
                        tc.optimal,
                        status=SolverStatus.ok,
                        lower_bound=0.0,
                        upper_bound=0.0,
                        msg='Ipopt 3.14.16: Solved To Acceptable Level.',
                    )
                model.x.set_value(5.0)
                return _make_results(
                    tc.optimal, status=SolverStatus.ok, lower_bound=5.0, upper_bound=5.0
                )

        class _TimeLimitedLBB(GDP_LBB_Solver):
            def reached_time_limit(self, config):
                if self._unsolved_leaf_encountered:
                    self.pyomo_results.solver.termination_condition = tc.maxTimeLimit
                    return True
                return False

        SolverFactory.register(tl_stub)(_TimeLimitAfterUnsolvedSolver)
        try:
            m_tl = ConcreteModel()
            m_tl.x = Var(bounds=(0, 10), initialize=1.0)
            m_tl.d1 = Disjunct()
            m_tl.d2 = Disjunct()
            m_tl.d1.c = Constraint(expr=m_tl.x**2 >= 25.0)
            m_tl.d2.c = Constraint(expr=m_tl.x**2 >= 36.0)
            m_tl.disj = Disjunction(expr=[m_tl.d1, m_tl.d2])
            m_tl.obj = Objective(expr=m_tl.x)

            res_tl = _TimeLimitedLBB().solve(
                m_tl, minlp_solver=tl_stub, relaxed_nlp_solver=tl_stub
            )
            self.assertEqual(res_tl.solver.termination_condition, tc.maxTimeLimit)
            self.assertEqual(res_tl.problem.lower_bound, float('-inf'))
            self.assertEqual(res_tl.problem.upper_bound, float('inf'))
        finally:
            SolverFactory.unregister(tl_stub)


if __name__ == '__main__':
    unittest.main()
