# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for preserving GAMS add_options lists across GDPopt solver call sites."""

from contextlib import contextmanager

import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.common.collections import Bunch
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_boolean_variable_lists,
    add_disjunct_list,
    add_disjunction_list,
    add_transformed_boolean_variable_list,
    add_util_block,
)
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver, SearchPhase
from pyomo.contrib.gdpopt.loa import GDP_LOA_Solver
from pyomo.contrib.gdpopt.solve_discrete_problem import solve_MILP_discrete_problem
from pyomo.contrib.gdpopt.solve_subproblem import configure_and_call_solver
from pyomo.contrib.gdpopt.util import apply_solver_time_limit, time_code
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverFactory, SolverResults, SolverStatus
from pyomo.opt import TerminationCondition as tc


@contextmanager
def _temporary_gams_stub(stub_cls):
    has_gams = 'gams' in SolverFactory
    orig_cls = SolverFactory.get_class('gams') if has_gams else None
    orig_doc = SolverFactory.doc('gams') if has_gams else None
    if has_gams:
        SolverFactory.unregister('gams')
    SolverFactory.register('gams')(stub_cls)
    try:
        yield
    finally:
        SolverFactory.unregister('gams')
        if orig_cls is not None:
            SolverFactory.register('gams', doc=orig_doc)(orig_cls)


class TestGDPoptGamsAddOptions(unittest.TestCase):
    def test_apply_solver_time_limit_preserves_caller_add_options_and_none(self):
        # Non-gams/non-multisolve solvers return early without touching timing
        untouched = {'options': {'mipgap': 0.01}}
        apply_solver_time_limit('glpk', untouched, Bunch(), time_limit=30)
        self.assertEqual(untouched, {'options': {'mipgap': 0.01}})

        timing = Bunch()
        with time_code(timing, 'total', is_main_timer=True):
            # Existing list is never mutated across repeated calls
            original = ['option optcr=0;']
            for _ in range(3):
                args = {'add_options': original}
                apply_solver_time_limit('gams', args, timing, time_limit=30)
                self.assertEqual(len(args['add_options']), 2)
                self.assertEqual(args['add_options'][0], 'option optcr=0;')
                self.assertRegex(args['add_options'][1], r'^option reslim=.+;$')
            self.assertEqual(original, ['option optcr=0;'])

            # Explicit add_options=None or omitted add_options works cleanly
            for base_args in ({'add_options': None}, {}):
                args = dict(base_args)
                apply_solver_time_limit('gams', args, timing, time_limit=30)
                self.assertEqual(len(args['add_options']), 1)
                self.assertRegex(args['add_options'][0], r'^option reslim=.+;$')

            # multisolve clamps time_limit
            ms_args = {'time_limit': 100}
            apply_solver_time_limit('multisolve', ms_args, timing, time_limit=15)
            self.assertLessEqual(ms_args['time_limit'], 15)

    def test_offline_gdpopt_callers_do_not_mutate_gams_add_options(self):
        seen_add_options = []

        class _StubGamsSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                seen_add_options.append(list(kwds.get('add_options', [])))
                for v in model.component_data_objects(pyo.Var, descend_into=True):
                    if not v.fixed and v.value is None:
                        v.set_value(v.lb if v.lb is not None else 0.0)
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = tc.optimal
                res.problem.lower_bound = 2.0
                res.problem.upper_bound = 2.0
                return res

        with _temporary_gams_stub(_StubGamsSolver):
            # 1. configure_and_call_solver (solve_subproblem.py)
            seen_add_options.clear()
            m_sub = pyo.ConcreteModel()
            m_sub.x = pyo.Var(bounds=(2, 10))
            m_sub.obj = pyo.Objective(expr=m_sub.x)
            timing = Bunch()
            sub_args = {'add_options': ['option optcr=0;']}
            with time_code(timing, 'total', is_main_timer=True):
                for _ in range(3):
                    configure_and_call_solver(
                        m_sub, 'gams', sub_args, 'NLP', timing, time_limit=30
                    )
            self.assertEqual(sub_args['add_options'], ['option optcr=0;'])
            self.assertEqual(len(seen_add_options), 3)
            for opts in seen_add_options:
                self.assertEqual(len(opts), 2)
                self.assertEqual(opts[0], 'option optcr=0;')
                self.assertRegex(opts[1], r'^option reslim=.+;$')

            # 2. solve_MILP_discrete_problem (solve_discrete_problem.py)
            seen_add_options.clear()
            m_disc = pyo.ConcreteModel()
            m_disc.x = pyo.Var(bounds=(2, 10))
            m_disc.obj = pyo.Objective(expr=m_disc.x)
            disc_util = add_util_block(m_disc)
            loa = GDP_LOA_Solver()
            loa.timing = Bunch()
            loa_cfg = loa.CONFIG()
            loa_cfg.mip_solver = 'gams'
            loa_cfg.mip_solver_args = {'add_options': ['option optcr=0;']}
            loa_cfg.time_limit = 30
            with time_code(loa.timing, 'total', is_main_timer=True):
                for _ in range(3):
                    solve_MILP_discrete_problem(disc_util, loa, loa_cfg)
            self.assertEqual(
                loa_cfg.mip_solver_args['add_options'], ['option optcr=0;']
            )
            self.assertEqual(len(seen_add_options), 3)
            for opts in seen_add_options:
                self.assertEqual(len(opts), 2)
                self.assertEqual(opts[0], 'option optcr=0;')
                self.assertRegex(opts[1], r'^option reslim=.+;$')

            # 3. GDP_LDSDA_Solver._solve_GDP_subproblem (ldsda.py)
            seen_add_options.clear()
            m_ldsda = pyo.ConcreteModel()
            m_ldsda.x = pyo.Var(bounds=(0, 10))
            m_ldsda.d1 = Disjunct()
            m_ldsda.d2 = Disjunct()
            m_ldsda.d1.c = pyo.Constraint(expr=m_ldsda.x >= 2)
            m_ldsda.d2.c = pyo.Constraint(expr=m_ldsda.x >= 4)
            m_ldsda.disj = Disjunction(expr=[m_ldsda.d1, m_ldsda.d2])
            m_ldsda.obj = pyo.Objective(expr=m_ldsda.x)
            ldsda = GDP_LDSDA_Solver()
            ldsda.timing = Bunch()
            ldsda.pyomo_results = SolverResults()
            ldsda.pyomo_results.problem.sense = pyo.minimize
            ldsda.LB = float('-inf')
            ldsda.UB = float('inf')
            ldsda.iteration = 0
            ldsda.log_formatter = '{:>9}   {:>15}   {:>20}   {:>11.5f}   {:>11.5f}   {:>8.2%}   {:>7.2f}  {}'
            ldsda.explored_point_set = set()
            orig_util = ldsda.original_util_block = add_util_block(m_ldsda)
            add_disjunct_list(orig_util)
            add_algebraic_variable_list(orig_util)
            add_boolean_variable_lists(orig_util)
            orig_util.config_disjunction_list = [m_ldsda.disj]
            orig_util.config_logical_constraint_list = None
            ldsda.working_model = m_ldsda.clone()
            ldsda.working_model_util_block = ldsda.working_model.find_component(
                orig_util
            )
            add_disjunction_list(ldsda.working_model_util_block)
            pyo.TransformationFactory('core.logical_to_linear').apply_to(
                ldsda.working_model
            )
            add_transformed_boolean_variable_list(ldsda.working_model_util_block)
            ldsda_cfg = ldsda.CONFIG()
            ldsda_cfg.minlp_solver = 'gams'
            ldsda_cfg.minlp_solver_args = {'add_options': ['option optcr=0;']}
            ldsda_cfg.starting_point = [1]
            ldsda_cfg.disjunction_list = [m_ldsda.disj]
            ldsda_cfg.time_limit = 30
            ldsda.get_external_information(ldsda.working_model_util_block, ldsda_cfg)
            with time_code(ldsda.timing, 'total', is_main_timer=True):
                for pt in ((1,), (2,), (1,)):
                    ldsda._solve_GDP_subproblem(pt, SearchPhase.NEIGHBOR, ldsda_cfg)
            self.assertEqual(
                ldsda_cfg.minlp_solver_args['add_options'], ['option optcr=0;']
            )
            self.assertEqual(len(seen_add_options), 3)
            for opts in seen_add_options:
                self.assertEqual(len(opts), 2)
                self.assertEqual(opts[0], 'option optcr=0;')
                self.assertRegex(opts[1], r'^option reslim=.+;$')

    @unittest.skipUnless(
        SolverFactory('gams').available(exception_flag=False)
        and SolverFactory('gams').license_is_valid(),
        'GAMS solver is not available',
    )
    def test_gams_loa_preserves_caller_add_options_live(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c = pyo.Constraint(expr=m.x >= 2)
        m.d2.c = pyo.Constraint(expr=m.x >= 4)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = pyo.Objective(expr=m.x)

        mip_args = {'add_options': ['option optcr=0;'], 'solver': 'cbc'}
        SolverFactory('gdpopt.loa').solve(
            m, mip_solver='gams', mip_solver_args=mip_args, time_limit=30
        )
        self.assertEqual(mip_args['add_options'], ['option optcr=0;'])


if __name__ == '__main__':
    unittest.main()
