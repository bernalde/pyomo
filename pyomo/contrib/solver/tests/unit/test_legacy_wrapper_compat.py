# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the BSD License.
# ____________________________________________________________________________________

import logging
import os

from pyomo.common.log import LoggingIntercept
import pyomo.common.unittest as unittest
from pyomo.contrib.solver.common import base
from pyomo.contrib.solver.common.results import (
    Results,
    SolutionStatus,
    TerminationCondition as V2TC,
)
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError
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


class _DummyV2Solver(base.SolverBase):
    """Minimal v2 solver that mimics Highs/Gurobi/SCIP/Xpress infeasible behavior."""

    def __init__(self, *, feasible=False, **kwds):
        super().__init__(**kwds)
        self._feasible = feasible

    def available(self):
        return True

    def version(self):
        return (1, 0, 0)

    def solve(self, model, **kwds):
        config = self.config(kwds)
        res = Results()
        if not self._feasible:
            if config.load_solutions:
                raise NoFeasibleSolutionError()
            res.termination_condition = V2TC.provenInfeasible
            res.solution_status = SolutionStatus.noSolution
            res.incumbent_objective = None
            res.objective_bound = None
            return res
        res.termination_condition = V2TC.convergenceCriteriaSatisfied
        res.solution_status = SolutionStatus.optimal
        res.incumbent_objective = 2.0
        res.objective_bound = 2.0

        class _Loader:
            def load_solution(self):
                model.x.set_value(2.0)

            def load_vars(self):
                model.x.set_value(2.0)

            def load_import_suffixes(self):
                pass

            def get_vars(self):
                return {model.x: 2.0}

        res.solution_loader = _Loader()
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

    def test_legacy_wrapper_loads_feasible_solution_when_load_solutions_true(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 5))
        m.obj = Objective(expr=m.x, sense=minimize)

        opt = _LegacyDummySolver(feasible=True)
        res = opt.solve(m, load_solutions=True)
        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 2.0)

    @unittest.skipUnless(highs_available, 'HiGHS not available')
    def test_legacy_highs_infeasible_lp_and_duals_and_gdpopt_ric(self):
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

        # 3. End-to-end gdpopt.ric using stock mip_solver='highs': the final
        # discrete master iteration becomes infeasible once integer cuts exhaust
        # all disjuncts, so gdpopt.ric must terminate optimally instead of crashing.
        if ipopt_available:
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


if __name__ == '__main__':
    unittest.main()
