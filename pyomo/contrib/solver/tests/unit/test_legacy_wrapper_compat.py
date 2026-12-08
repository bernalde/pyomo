# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import logging
import os

from pyomo.common.collections import ComponentMap
from pyomo.common.config import ConfigValue
from pyomo.common.log import LoggingIntercept
import pyomo.common.unittest as unittest
from pyomo.contrib.solver.common import base
from pyomo.contrib.solver.common.results import (
    Results,
    SolutionStatus,
    TerminationCondition as V2TC,
)
from pyomo.contrib.solver.common.solution_loader import SolutionLoader
from pyomo.contrib.solver.common.util import (
    NoFeasibleSolutionError,
    NoOptimalSolutionError,
)
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    Objective,
    SolverFactory,
    Suffix,
    Var,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import TerminationCondition as tc

highs_available = SolverFactory('highs').available(exception_flag=False)
ipopt_available = SolverFactory('ipopt').available(exception_flag=False)
ipopt_v2_available = SolverFactory('ipopt_v2').available(exception_flag=False)
gams_v2_available = SolverFactory('gams_v2').available(exception_flag=False)


class _DummyV2Solver(base.SolverBase):
    """Minimal v2 solver that mimics Highs/Gurobi/SCIP/Xpress infeasible behavior."""

    def __init__(self, *, feasible=False, status=None, **kwds):
        super().__init__(**kwds)
        self._feasible = feasible
        self._status = status

    def available(self):
        return True

    def version(self):
        return (1, 0, 0)

    def solve(self, model, **kwds):
        config = self.config(kwds)
        res = Results()
        if not self._feasible:
            if config.raise_exception_on_nonoptimal_result:
                raise NoOptimalSolutionError()
            if config.load_solutions:
                raise NoFeasibleSolutionError()
            res.termination_condition = V2TC.provenInfeasible
            res.solution_status = SolutionStatus.noSolution
            res.incumbent_objective = None
            res.objective_bound = None
            return res
        res.termination_condition = V2TC.convergenceCriteriaSatisfied
        res.solution_status = (
            self._status if self._status is not None else SolutionStatus.optimal
        )
        res.incumbent_objective = 2.0
        res.objective_bound = 2.0

        class _Loader(SolutionLoader):
            def load_solution(self):
                model.x.set_value(2.0)

            def load_vars(self, vars_to_load=None):
                model.x.set_value(2.0)

            def load_import_suffixes(self):
                pass

            def get_primals(self, vars_to_load=None):
                return ComponentMap([(model.x, 2.0)])

            def get_vars(self):
                return ComponentMap([(model.x, 2.0)])

        res.solution_loader = _Loader()
        if config.load_solutions:
            res.solution_loader.load_solution()
        return res


class _LegacyDummySolver(base.LegacySolverWrapper, _DummyV2Solver):
    pass


class TestLegacySolverWrapperCompat(unittest.TestCase):
    def test_map_config_omitted_keepfiles_does_not_warn_or_set_working_dir(self):
        solver = _LegacyDummySolver()
        with LoggingIntercept(level=logging.WARNING) as log:
            solver._map_config(options={'threads': 1})
        self.assertEqual(log.getvalue(), '')
        self.assertIsNone(solver.config.working_dir)

        # Explicitly passing keepfiles=False does not warn or mutate working_dir
        solver_false = _LegacyDummySolver()
        with LoggingIntercept(level=logging.WARNING) as log_false:
            solver_false._map_config(keepfiles=False)
        self.assertEqual(log_false.getvalue(), '')
        self.assertIsNone(solver_false.config.working_dir)

        # Config keepfiles=False does not warn or mutate working_dir
        solver_opt_false = _LegacyDummySolver()
        solver_opt_false.config.declare('keepfiles', ConfigValue(default=False))
        with LoggingIntercept(level=logging.WARNING) as log_cfg_false:
            solver_opt_false._map_config()
        self.assertEqual(log_cfg_false.getvalue(), '')
        self.assertIsNone(solver_opt_false.config.working_dir)

        # Config keepfiles=True warns and sets working_dir=cwd
        solver_opt_true = _LegacyDummySolver()
        solver_opt_true.config.declare('keepfiles', ConfigValue(default=True))
        with LoggingIntercept(level=logging.WARNING) as log_cfg_true:
            solver_opt_true._map_config()
        self.assertIn('keepfiles', log_cfg_true.getvalue())
        self.assertEqual(solver_opt_true.config.working_dir, os.getcwd())

        # Explicitly passing keepfiles=True still warns and sets working_dir=cwd
        with LoggingIntercept(level=logging.WARNING) as log_warn:
            solver._map_config(keepfiles=True)
        self.assertIn('keepfiles', log_warn.getvalue())
        self.assertEqual(solver.config.working_dir, os.getcwd())

    def test_legacy_wrapper_returns_infeasible_results_without_raising(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.c = Constraint(expr=m.x >= 2)
        m.obj = Objective(expr=m.x, sense=minimize)

        opt = _LegacyDummySolver(feasible=False)
        res = opt.solve(m, load_solutions=True)
        self.assertEqual(res.solver.termination_condition, tc.infeasible)
        self.assertIsNone(m.x.value)

        # load_solutions=False also succeeds with empty solution list
        res_noload = opt.solve(m, load_solutions=False)
        self.assertEqual(res_noload.solver.termination_condition, tc.infeasible)
        self.assertEqual(len(res_noload.solution), 0)

        # raise_exception_on_nonoptimal_result restores config.load_solutions
        with self.assertRaises(NoOptimalSolutionError):
            opt.solve(m, load_solutions=True, raise_exception_on_nonoptimal_result=True)
        self.assertTrue(opt.config.load_solutions)

    def test_legacy_wrapper_loads_feasible_and_unknown_status_solutions(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 5))
        m.obj = Objective(expr=m.x, sense=minimize)

        opt = _LegacyDummySolver(feasible=True)
        res = opt.solve(m, load_solutions=True)
        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 2.0)

        # load_solutions=False populates legacy results.solution without mutating m.x
        m.x.set_value(None)
        res_noload = opt.solve(m, load_solutions=False)
        self.assertIsNone(m.x.value)
        self.assertEqual(len(res_noload.solution), 1)
        m.solutions.load_from(res_noload)
        self.assertAlmostEqual(value(m.x), 2.0)

        # Non-noSolution statuses (e.g. SolutionStatus.unknown from max_iter) load iterates
        m.x.set_value(None)
        opt_unknown = _LegacyDummySolver(feasible=True, status=SolutionStatus.unknown)
        opt_unknown.solve(m, load_solutions=True)
        self.assertAlmostEqual(value(m.x), 2.0)

    @unittest.skipUnless(highs_available, 'HiGHS not available')
    def test_legacy_highs_infeasible_lp_and_duals(self):
        # 1. Direct infeasible LP via legacy SolverFactory('highs') must return
        # TerminationCondition.infeasible instead of raising NoFeasibleSolutionError
        m_inf = ConcreteModel()
        m_inf.x = Var(bounds=(0, 1))
        m_inf.c = Constraint(expr=m_inf.x >= 2)
        m_inf.obj = Objective(expr=m_inf.x, sense=minimize)

        opt = SolverFactory('highs')
        res_inf = opt.solve(m_inf)
        self.assertEqual(res_inf.solver.termination_condition, tc.infeasible)

        # 2. Feasible LP with dual suffix still loads primals and duals
        m_lp = ConcreteModel()
        m_lp.x = Var(bounds=(0, 10))
        m_lp.c = Constraint(expr=m_lp.x >= 3)
        m_lp.obj = Objective(expr=2 * m_lp.x, sense=minimize)
        m_lp.dual = Suffix(direction=Suffix.IMPORT)

        res_lp = opt.solve(m_lp)
        self.assertEqual(res_lp.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m_lp.x), 3.0, places=6)
        self.assertAlmostEqual(m_lp.dual[m_lp.c], 2.0, places=6)

    @unittest.skipUnless(
        highs_available and ipopt_available, 'HiGHS and Ipopt not available'
    )
    def test_gdpopt_ric_with_legacy_highs(self):
        # End-to-end gdpopt.ric using stock mip_solver='highs': the final
        # discrete master iteration becomes infeasible once integer cuts exhaust
        # all disjuncts, so gdpopt.ric must terminate optimally instead of crashing.
        m_gdp = ConcreteModel()
        m_gdp.x = Var(bounds=(0, 10), initialize=2.0)
        m_gdp.d1 = Disjunct()
        m_gdp.d1.c = Constraint(expr=m_gdp.x**2 >= 9.0)
        m_gdp.d2 = Disjunct()
        m_gdp.d2.c = Constraint(expr=m_gdp.x**2 >= 4.0)
        m_gdp.disj = Disjunction(expr=[m_gdp.d1, m_gdp.d2])
        m_gdp.obj = Objective(expr=m_gdp.x, sense=minimize)

        res_gdp = SolverFactory('gdpopt.ric').solve(
            m_gdp, mip_solver='highs', nlp_solver='ipopt'
        )
        self.assertEqual(res_gdp.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m_gdp.x), 2.0, places=5)

    @unittest.skipUnless(ipopt_v2_available, 'ipopt_v2 not available')
    def test_ipopt_v2_empty_model_and_nonconverged_iterate(self):
        opt = SolverFactory('ipopt_v2')
        # Empty model should return legacy results rather than KeyError
        res_empty = opt.solve(ConcreteModel())
        self.assertEqual(res_empty.solver.termination_condition, tc.unknown)

        # max_iter=1 (SolutionStatus.unknown) still loads primal iterate
        m = ConcreteModel()
        m.x = Var(initialize=5.0)
        m.y = Var(initialize=5.0)
        m.obj = Objective(expr=(1 - m.x) ** 2 + 100 * (m.y - m.x**2) ** 2)
        res_iter = opt.solve(m, options={'max_iter': 1})
        self.assertEqual(res_iter.solver.termination_condition, tc.maxIterations)
        self.assertNotAlmostEqual(value(m.x), 5.0, places=4)

        # Locally infeasible NLP (SolutionStatus.infeasible) still loads iterate
        m_inf = ConcreteModel()
        m_inf.x = Var(initialize=1.0)
        m_inf.c = Constraint(expr=m_inf.x**2 == -1.0)
        m_inf.obj = Objective(expr=m_inf.x)
        res_inf = SolverFactory('ipopt_v2').solve(m_inf)
        self.assertEqual(res_inf.solver.termination_condition, tc.infeasible)
        self.assertNotAlmostEqual(value(m_inf.x), 1.0, places=4)

    @unittest.skipUnless(gams_v2_available, 'gams_v2 not available')
    def test_gams_v2_feasibility_model_without_objective(self):
        m = ConcreteModel()
        m.x = Var(bounds=(2, 5))
        m.c = Constraint(expr=m.x >= 2)
        res = SolverFactory('gams_v2').solve(m)
        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertGreaterEqual(value(m.x), 2.0 - 1e-6)


if __name__ == '__main__':
    unittest.main()
