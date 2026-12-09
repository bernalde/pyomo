# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

from pyomo.common.collections import ComponentSet
from pyomo.common.dependencies import numpy, numpy_available
import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver
from pyomo.contrib.gdpopt.tests.four_stage_dynamic_model import build_model
from pyomo.core.expr.logical_expr import exactly, land
from pyomo.environ import (
    Binary,
    Block,
    BooleanVar,
    ConcreteModel,
    Constraint,
    LogicalConstraint,
    Objective,
    Param,
    SolverFactory,
    TransformationFactory,
    Var,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction


class TestLDSDAAutoExternalVars(unittest.TestCase):
    """Tests for disjunctions-first automatic external variable detection and
    starting-point inference in GDPopt LDSDA."""

    def setUp(self):
        self.solver = GDP_LDSDA_Solver()
        self.config = self.solver.CONFIG()

        self.model = ConcreteModel()
        self.model.util_block = Block()
        self.model.util_block.external_var_info_list = []

    def test_autodetect_disjunctions_first_even_with_auxiliary_exactly_constraints(
        self,
    ):
        """Top-level active XOR disjunctions are selected first and are never
        dropped when auxiliary, duplicate, or cross-disjunction Exactly(1)
        logical constraints are also present."""
        m = self.model
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d3 = Disjunct()
        m.d4 = Disjunct()
        m.disj1 = Disjunction(expr=[m.d1, m.d2])
        m.disj2 = Disjunction(expr=[m.d3, m.d4])
        m.aux = BooleanVar([1, 2])
        # Duplicate, auxiliary, and cross-disjunction Exactly(1) constraints
        m.dup_lc = LogicalConstraint(
            expr=exactly(1, m.d2.indicator_var, m.d1.indicator_var)
        )
        m.aux_lc = LogicalConstraint(expr=exactly(1, m.aux[1], m.aux[2]))
        m.cross_lc = LogicalConstraint(
            expr=exactly(1, m.d1.indicator_var, m.d3.indicator_var)
        )

        self.solver.get_external_information(m.util_block, self.config)

        info = m.util_block.external_var_info_list
        self.assertEqual(len(info), 2)
        self.assertEqual(
            [list(ext.Boolean_vars) for ext in info],
            [
                [m.d1.indicator_var, m.d2.indicator_var],
                [m.d3.indicator_var, m.d4.indicator_var],
            ],
        )
        self.assertEqual([ext.UB for ext in info], [2, 2])
        self.assertEqual(self.solver.number_of_external_variables, 2)
        self.assertEqual(self.solver.current_point, (1, 1))

    def test_autodetect_four_stage_model_variants_select_stage_disjunctions(self):
        """Both mode_transfer=True and mode_transfer=False select the 4 top-level
        stage XOR disjunctions under disjunctions-first auto-detection."""
        for mode_transfer in (True, False):
            m = build_model(mode_transfer=mode_transfer)
            m.util_block = Block()
            solver = GDP_LDSDA_Solver()
            config = solver.CONFIG()
            solver.get_external_information(m.util_block, config)

            info = m.util_block.external_var_info_list
            self.assertEqual(len(info), 4)
            self.assertEqual([ext.UB for ext in info], [3, 3, 3, 3])
            self.assertEqual(solver.current_point, (1, 1, 1, 1))

    def test_autodetect_fallback_to_disjoint_exactly_constraints_and_subblocks(self):
        """Falls back to disjoint top-level Exactly(1) constraints (including
        sub-blocks) when no top-level XOR disjunctions exist, deduplicating
        identical variable sets."""
        m = self.model
        m.b = BooleanVar([1, 2, 3])
        m.lc1 = LogicalConstraint(expr=exactly(1, m.b[1], m.b[2]))
        m.lc1_dup = LogicalConstraint(expr=exactly(1, m.b[2], m.b[1]))
        m.sub = Block()
        m.sub.c = BooleanVar([1, 2])
        m.sub.lc2 = LogicalConstraint(expr=exactly(1, m.sub.c[1], m.sub.c[2]))

        self.solver.get_external_information(m.util_block, self.config)

        info = m.util_block.external_var_info_list
        self.assertEqual(len(info), 2)
        self.assertEqual(list(info[0].Boolean_vars), [m.b[1], m.b[2]])
        self.assertEqual(list(info[1].Boolean_vars), [m.sub.c[1], m.sub.c[2]])

    def test_autodetect_rejects_overlapping_exactly_constraints_and_disjunctions(self):
        """Auto-detection raises ValueError when distinct Exactly(1) constraints
        or distinct XOR disjunctions share Boolean variables."""
        m = self.model
        m.b = BooleanVar([1, 2, 3])
        m.lc1 = LogicalConstraint(expr=exactly(1, m.b[1], m.b[2]))
        m.lc2 = LogicalConstraint(expr=exactly(1, m.b[2], m.b[3]))

        with self.assertRaisesRegex(ValueError, "share Boolean variables"):
            self.solver.get_external_information(m.util_block, self.config)

        m2 = ConcreteModel()
        m2.util_block = Block()
        m2.d1 = Disjunct()
        m2.d2 = Disjunct()
        m2.d3 = Disjunct()
        m2.disj1 = Disjunction(expr=[m2.d1, m2.d2])
        m2.disj2 = Disjunction(expr=[m2.d2, m2.d3])
        with self.assertRaisesRegex(ValueError, "share indicator variables"):
            GDP_LDSDA_Solver().get_external_information(
                m2.util_block, GDP_LDSDA_Solver.CONFIG()
            )

    def test_autodetect_skips_nested_inactive_non_xor_and_ineligible_constraints(self):
        """Skips nested Disjunct components, inactive components, non-XOR
        disjunctions, Exactly(N!=1), unfixed/boolean N, empty/compound/duplicate
        Exactly constraints, and empty/duplicate disjunctions."""
        m = self.model
        m.b1 = BooleanVar()
        m.b2 = BooleanVar()
        m.b3 = BooleanVar()
        m.unfixed_k = Var(initialize=1)
        m.lc_two = LogicalConstraint(expr=exactly(2, m.b1, m.b2, m.b3))
        m.lc_zero = LogicalConstraint(expr=exactly(0, m.b1, m.b2))
        m.lc_bool = LogicalConstraint(expr=exactly(True, m.b1, m.b2))
        m.lc_unfixed = LogicalConstraint(expr=exactly(m.unfixed_k, m.b1, m.b2))
        m.lc_empty = LogicalConstraint(expr=exactly(1))
        m.lc_compound = LogicalConstraint(expr=exactly(1, land(m.b1, m.b2), m.b3))
        m.lc_dup_var = LogicalConstraint(expr=exactly(1, m.b1, m.b1))
        m.lc_inactive = LogicalConstraint(expr=exactly(1, m.b1, m.b2))
        m.lc_inactive.deactivate()

        m.d_or1 = Disjunct()
        m.d_or2 = Disjunct()
        m.disj_or = Disjunction(expr=[m.d_or1, m.d_or2], xor=False)

        m.d_inact1 = Disjunct()
        m.d_inact2 = Disjunct()
        m.disj_inactive = Disjunction(expr=[m.d_inact1, m.d_inact2])
        m.disj_inactive.deactivate()

        m.disj_empty = Disjunction(expr=[])

        m.d_dup = Disjunct()
        m.disj_dup_disjunct = Disjunction(expr=[m.d_dup, m.d_dup])

        m.d_all_off = Disjunct()
        m.d_all_off.deactivate()
        m.disj_all_off = Disjunction(expr=[m.d_all_off])

        # Valid top-level XOR disjunction containing nested Disjunction and LC,
        # plus a duplicate top-level XOR disjunction over the same disjuncts.
        m.d_top1 = Disjunct()
        m.d_top2 = Disjunct()
        m.d_top1.nb1 = BooleanVar()
        m.d_top1.nb2 = BooleanVar()
        m.d_top1.nested_lc = LogicalConstraint(
            expr=exactly(1, m.d_top1.nb1, m.d_top1.nb2)
        )
        m.d_top1.inner_d1 = Disjunct()
        m.d_top1.inner_d2 = Disjunct()
        m.d_top1.nested_disj = Disjunction(expr=[m.d_top1.inner_d1, m.d_top1.inner_d2])
        m.disj_valid = Disjunction(expr=[m.d_top1, m.d_top2], xor=True)
        m.disj_valid_dup = Disjunction(expr=[m.d_top2, m.d_top1], xor=True)

        self.solver.get_external_information(m.util_block, self.config)

        info = m.util_block.external_var_info_list
        self.assertEqual(len(info), 1)
        self.assertEqual(
            ComponentSet(info[0].Boolean_vars),
            ComponentSet([m.d_top1.indicator_var, m.d_top2.indicator_var]),
        )

    def test_autodetect_accepts_mutable_param_one_and_excludes_deactivated_disjunct(
        self,
    ):
        """Accepts fixed Param(1) in Exactly, and excludes deactivated Disjuncts
        when auto-detecting XOR disjunctions."""
        m = self.model
        m.k = Param(initialize=1, mutable=True)
        m.b1 = BooleanVar()
        m.b2 = BooleanVar()
        m.lc_param = LogicalConstraint(expr=exactly(m.k, m.b1, m.b2))

        self.solver.get_external_information(m.util_block, self.config)
        self.assertEqual(len(m.util_block.external_var_info_list), 1)
        self.assertEqual(
            list(m.util_block.external_var_info_list[0].Boolean_vars), [m.b1, m.b2]
        )

        m2 = ConcreteModel()
        m2.util_block = Block()
        m2.d1 = Disjunct()
        m2.d2 = Disjunct()
        m2.d3 = Disjunct()
        m2.d1.deactivate()
        m2.disj = Disjunction(expr=[m2.d1, m2.d2, m2.d3])

        solver2 = GDP_LDSDA_Solver()
        solver2.get_external_information(m2.util_block, solver2.CONFIG())
        info2 = m2.util_block.external_var_info_list
        self.assertEqual(len(info2), 1)
        self.assertEqual(
            list(info2[0].Boolean_vars), [m2.d2.indicator_var, m2.d3.indicator_var]
        )
        self.assertEqual(info2[0].UB, 2)
        self.assertEqual(solver2.current_point, (1,))

    def test_autodetect_raises_and_cleans_temp_list_when_no_sources_exist(self):
        """Raises ValueError and cleans up auto_logical_constraint_list when no
        eligible XOR Disjunction or Exactly(1) LogicalConstraint exists."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 1)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2)
        m.disj_or = Disjunction(expr=[m.d1, m.d2], xor=False)
        m.obj = Objective(expr=m.x, sense=minimize)

        solver = GDP_LDSDA_Solver()
        with self.assertRaisesRegex(
            ValueError, "Could not automatically detect external variables"
        ):
            solver.solve(m, minlp_solver='glpk')
        self.assertFalse(
            hasattr(solver.working_model_util_block, 'auto_logical_constraint_list')
        )

    def test_explicit_empty_list_does_not_trigger_autodetect(self):
        """Explicitly passing an empty disjunction_list preserves caller intent
        instead of falling back to auto-detection."""
        m = self.model
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.disj = Disjunction(expr=[m.d1, m.d2])

        self.config.disjunction_list = []
        m.util_block.config_disjunction_list = []
        self.config.starting_point = [1]

        with self.assertRaisesRegex(
            ValueError, "length of the provided starting point"
        ):
            self.solver.get_external_information(m.util_block, self.config)

    def test_explicit_invalid_constraints_and_empty_disjunction_raise(self):
        """Explicit logical_constraint_list rejects Exactly(0), unfixed/boolean N,
        empty/compound/duplicate-variable Exactly(1); explicit disjunction_list
        rejects empty disjunctions."""
        m = self.model
        m.b1 = BooleanVar()
        m.b2 = BooleanVar()
        m.unfixed_k = Var(initialize=1)
        m.lc_zero = LogicalConstraint(expr=exactly(0, m.b1, m.b2))
        m.lc_unfixed = LogicalConstraint(expr=exactly(m.unfixed_k, m.b1, m.b2))
        m.lc_bool = LogicalConstraint(expr=exactly(True, m.b1, m.b2))
        m.lc_empty = LogicalConstraint(expr=exactly(1))
        m.lc_compound = LogicalConstraint(expr=exactly(1, land(m.b1, m.b2), m.b2))
        m.lc_dup = LogicalConstraint(expr=exactly(1, m.b1, m.b1))
        m.disj_empty = Disjunction(expr=[])

        for lc in (m.lc_zero, m.lc_unfixed, m.lc_bool):
            self.config.logical_constraint_list = [lc]
            m.util_block.config_logical_constraint_list = [lc]
            self.config.starting_point = [1]
            with self.assertRaisesRegex(
                ValueError, "only works for exactly_number = 1"
            ):
                self.solver.get_external_information(m.util_block, self.config)

        for lc, pattern in (
            (m.lc_empty, "one or more BooleanVar"),
            (m.lc_compound, "one or more BooleanVar"),
            (m.lc_dup, "distinct BooleanVar"),
        ):
            self.config.logical_constraint_list = [lc]
            m.util_block.config_logical_constraint_list = [lc]
            self.config.starting_point = [1]
            with self.assertRaisesRegex(ValueError, pattern):
                self.solver.get_external_information(m.util_block, self.config)

        self.config.logical_constraint_list = None
        self.config.disjunction_list = [m.disj_empty]
        m.util_block.config_disjunction_list = [m.disj_empty]
        self.config.starting_point = [1]
        with self.assertRaisesRegex(ValueError, "does not contain any disjuncts"):
            self.solver.get_external_information(m.util_block, self.config)

    def test_explicit_combined_lists_and_starting_point_inference(self):
        """Explicit logical_constraint_list and disjunction_list work together
        with starting_point=None."""
        m = self.model
        m.b1 = BooleanVar(initialize=False)
        m.b2 = BooleanVar(initialize=True)
        m.lc = LogicalConstraint(expr=exactly(1, m.b1, m.b2))
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d3 = Disjunct()
        m.d3.indicator_var.value = True
        m.disj = Disjunction(expr=[m.d1, m.d2, m.d3])

        self.config.logical_constraint_list = [m.lc]
        self.config.disjunction_list = [m.disj]
        m.util_block.config_logical_constraint_list = [m.lc]
        m.util_block.config_disjunction_list = [m.disj]
        self.config.starting_point = None

        self.solver.get_external_information(m.util_block, self.config)

        self.assertEqual(self.solver.number_of_external_variables, 2)
        self.assertEqual(self.solver.current_point, (2, 3))

    def test_starting_point_inference_from_boolean_and_binary_values(self):
        """Infers 1-based starting coordinates from fixed-True, unique True
        Booleans or associated binaries, respects explicit False over binary
        values, avoids fixed-False Booleans/fixed-0 binaries, and falls back
        on ambiguous or fractional values."""
        m = self.model
        # Group 1: unique True Boolean at index 2
        m.g1 = BooleanVar([1, 2, 3])
        m.g1[1].value = False
        m.g1[2].value = True
        m.g1[3].value = False
        m.lc1 = LogicalConstraint(expr=exactly(1, m.g1[1], m.g1[2], m.g1[3]))

        # Group 2: ambiguous unfixed True -> fallback to first non-fixed-False (1)
        m.g2 = BooleanVar([1, 2, 3])
        m.g2[2].value = True
        m.g2[3].value = True
        m.lc2 = LogicalConstraint(expr=exactly(1, m.g2[1], m.g2[2], m.g2[3]))

        # Group 3: Boolean None, associated binary has unique 1 at idx 3
        m.g3 = BooleanVar([1, 2, 3])
        m.y3 = Var([1, 2, 3], domain=Binary)
        for k in [1, 2, 3]:
            m.g3[k].associate_binary_var(m.y3[k])
        m.y3[1].value = 0.0
        m.y3[2].value = 0.0
        m.y3[3].value = 1.0
        m.lc3 = LogicalConstraint(expr=exactly(1, m.g3[1], m.g3[2], m.g3[3]))

        # Group 4: associated binary has fractional value 0.6 -> ignored -> LB=1
        m.g4 = BooleanVar([1, 2])
        m.y4 = Var([1, 2], domain=Binary)
        for k in [1, 2]:
            m.g4[k].associate_binary_var(m.y4[k])
        m.y4[2].set_value(0.6, skip_validation=True)
        m.lc4 = LogicalConstraint(expr=exactly(1, m.g4[1], m.g4[2]))

        # Group 5: Boolean explicitly False takes precedence over stale binary 1.0
        m.g5 = BooleanVar([1, 2])
        m.y5 = Var([1, 2], domain=Binary)
        for k in [1, 2]:
            m.g5[k].associate_binary_var(m.y5[k])
        m.g5[2].value = False
        m.y5[2].value = 1.0
        m.lc5 = LogicalConstraint(expr=exactly(1, m.g5[1], m.g5[2]))

        # Group 6: first Boolean fixed to False -> skips to index 2
        m.g6 = BooleanVar([1, 2, 3])
        m.g6[1].fix(False)
        m.lc6 = LogicalConstraint(expr=exactly(1, m.g6[1], m.g6[2], m.g6[3]))

        # Group 7: unique fixed-True at index 3 overrides stale unfixed True at 1
        m.g7 = BooleanVar([1, 2, 3])
        m.g7[1].value = True
        m.g7[3].fix(True)
        m.lc7 = LogicalConstraint(expr=exactly(1, m.g7[1], m.g7[2], m.g7[3]))

        # Group 8: associated binary fixed to 0 at index 1 -> skips to index 2
        m.g8 = BooleanVar([1, 2, 3])
        m.y8 = Var([1, 2, 3], domain=Binary)
        for k in [1, 2, 3]:
            m.g8[k].associate_binary_var(m.y8[k])
        m.y8[1].fix(0)
        m.lc8 = LogicalConstraint(expr=exactly(1, m.g8[1], m.g8[2], m.g8[3]))

        self.solver.get_external_information(m.util_block, self.config)

        self.assertEqual(self.solver.current_point, (2, 1, 3, 1, 1, 2, 3, 2))

    def test_autodetect_with_explicit_starting_point_validation_and_types(self):
        """Explicit starting_point (including generators and NumPy integers)
        validates length, integrality, and bounds and normalizes to Python int."""
        m = self.model
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.disj = Disjunction(expr=[m.d1, m.d2])

        self.config.starting_point = (x for x in [2])
        self.solver.get_external_information(m.util_block, self.config)
        self.assertEqual(self.solver.number_of_external_variables, 1)
        self.assertEqual(self.solver.current_point, (2,))
        self.assertIs(type(self.solver.current_point[0]), int)

        if numpy_available:
            self.config.starting_point = [numpy.int64(2)]
            self.solver.get_external_information(m.util_block, self.config)
            self.assertEqual(self.solver.current_point, (2,))
            self.assertIs(type(self.solver.current_point[0]), int)

        self.config.starting_point = [1, 2]
        with self.assertRaisesRegex(
            ValueError, "length of the provided starting point"
        ):
            self.solver.get_external_information(m.util_block, self.config)

        bad_points = [[0], [3], [1.5], [True]]
        if numpy_available:
            bad_points.append([numpy.bool_(True)])
        for bad_point in bad_points:
            self.config.starting_point = bad_point
            with self.assertRaisesRegex(ValueError, "must be an integer in"):
                self.solver.get_external_information(m.util_block, self.config)

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_solve_end_to_end_autodetect_disjunctions_no_starting_point(self):
        """Solves a two-disjunction linear GDP via gdpopt.ldsda without
        providing disjunction_list, logical_constraint_list, or starting_point,
        and supports generator starting points."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.y = Var(bounds=(0, 10))

        m.dx = Disjunct([1, 2, 3])
        m.dx[1].c = Constraint(expr=m.x >= 6)
        m.dx[2].c = Constraint(expr=m.x >= 2)
        m.dx[3].c = Constraint(expr=m.x >= 4)
        m.disj_x = Disjunction(expr=[m.dx[1], m.dx[2], m.dx[3]])

        m.dy = Disjunct([1, 2, 3])
        m.dy[1].c = Constraint(expr=m.y >= 5)
        m.dy[2].c = Constraint(expr=m.y >= 3)
        m.dy[3].c = Constraint(expr=m.y >= 1)
        m.disj_y = Disjunction(expr=[m.dy[1], m.dy[2], m.dy[3]])

        m.dx[3].indicator_var.value = True
        m.dy[1].indicator_var.value = True
        m.obj = Objective(expr=m.x + m.y, sense=minimize)

        # iterlim=0 evaluates inferred (3, 1) and cleans temporary list
        m_init_only = m.clone()
        solver_init = GDP_LDSDA_Solver()
        solver_init.solve(m_init_only, minlp_solver='glpk', iterlim=0)
        self.assertEqual(solver_init.current_point, (3, 1))
        self.assertFalse(
            hasattr(
                solver_init.working_model_util_block, 'auto_logical_constraint_list'
            )
        )
        self.assertAlmostEqual(value(m_init_only.obj), 9.0, places=5)
        self.assertTrue(value(m_init_only.dx[3].indicator_var))
        self.assertTrue(value(m_init_only.dy[1].indicator_var))

        # Generator starting_point through full solve()
        m_gen = m.clone()
        solver_gen = GDP_LDSDA_Solver()
        solver_gen.solve(
            m_gen, minlp_solver='glpk', starting_point=(k for k in (1, 2)), iterlim=0
        )
        self.assertEqual(solver_gen.current_point, (1, 2))
        self.assertAlmostEqual(value(m_gen.obj), 9.0, places=5)

        # Full solve from inferred (3, 1) reaches global optimum (2, 3)
        SolverFactory('gdpopt.ldsda').solve(m, minlp_solver='glpk')
        self.assertAlmostEqual(value(m.obj), 3.0, places=5)
        self.assertTrue(value(m.dx[2].indicator_var))
        self.assertTrue(value(m.dy[3].indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_solve_end_to_end_autodetect_skips_deactivated_disjunct(self):
        """Auto-detection excludes a deactivated Disjunct so gdp.bigm does not
        fail when solving with starting_point=None."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 1)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 5)
        m.d3 = Disjunct()
        m.d3.c = Constraint(expr=m.x >= 3)
        m.d1.deactivate()
        m.disj = Disjunction(expr=[m.d1, m.d2, m.d3])
        m.obj = Objective(expr=m.x, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(m, minlp_solver='glpk')

        self.assertAlmostEqual(value(m.obj), 3.0, places=5)
        self.assertFalse(value(m.d1.indicator_var))
        self.assertTrue(value(m.d3.indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_solve_end_to_end_autodetect_exactly_fallback_without_disjunctions(self):
        """When a model has algebraic discrete variables and top-level
        Exactly(1) constraints without disjunctions, LDSDA captures them before
        logical_to_linear, cleans up the temporary list, and solves cleanly."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.b = BooleanVar([1, 2, 3])
        m.y = Var([1, 2, 3], domain=Binary)
        costs = {1: 7.0, 2: 2.5, 3: 5.0}
        for k in [1, 2, 3]:
            m.b[k].associate_binary_var(m.y[k])
        m.c = Constraint([1, 2, 3], rule=lambda mod, k: mod.x >= costs[k] * mod.y[k])
        m.choose_one = LogicalConstraint(expr=exactly(1, m.b[1], m.b[2], m.b[3]))
        m.b[3].value = True
        m.obj = Objective(expr=m.x, sense=minimize)

        solver = GDP_LDSDA_Solver()
        solver.solve(m, minlp_solver='glpk')

        self.assertFalse(
            hasattr(solver.working_model_util_block, 'auto_logical_constraint_list')
        )
        self.assertEqual(solver.number_of_external_variables, 1)
        self.assertAlmostEqual(value(m.obj), 2.5, places=5)
        self.assertTrue(value(m.b[2]))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_solve_end_to_end_disjunctions_kept_with_auxiliary_exactly_lc(self):
        """Regression test: auxiliary Exactly(1) constraints alongside top-level
        XOR disjunctions do not cause auto-detection to drop the disjunctions."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.dx = Disjunct([1, 2, 3])
        m.dx[1].c = Constraint(expr=m.x >= 6.0)
        m.dx[2].c = Constraint(expr=m.x >= 2.0)
        m.dx[3].c = Constraint(expr=m.x >= 5.0)
        m.disj_x = Disjunction(expr=[m.dx[1], m.dx[2], m.dx[3]])
        m.aux = BooleanVar([1, 2])
        m.aux_lc = LogicalConstraint(expr=exactly(1, m.aux[1], m.aux[2]))
        m.obj = Objective(expr=m.x, sense=minimize)

        solver = GDP_LDSDA_Solver()
        solver.solve(m, minlp_solver='glpk')

        self.assertEqual(solver.number_of_external_variables, 1)
        self.assertEqual(
            list(
                solver.working_model_util_block.external_var_info_list[0].Boolean_vars
            ),
            [
                solver.working_model.dx[1].indicator_var,
                solver.working_model.dx[2].indicator_var,
                solver.working_model.dx[3].indicator_var,
            ],
        )
        self.assertAlmostEqual(value(m.obj), 2.0, places=5)
        self.assertTrue(value(m.dx[2].indicator_var))

    @unittest.skipUnless(
        SolverFactory('gams').available(False)
        and SolverFactory('gams').license_is_valid(),
        "gams solver not available",
    )
    def test_solve_four_stage_dynamic_model_autodetect(self):
        """Solves the 4-stage dynamic GDP benchmark with mode_transfer=True
        using automatic disjunctions-first detection and starting_point=None."""
        model = build_model(mode_transfer=True)

        discretizer = TransformationFactory('dae.collocation')
        discretizer.apply_to(model, nfe=10, ncp=3, scheme='LAGRANGE-RADAU')
        for disjunct in model.component_data_objects(ctype=Disjunct):
            for constraint in disjunct.component_objects(ctype=Constraint):
                constraint._constructed = False
                constraint.construct()

        for dxdt in model.component_data_objects(ctype=Var, descend_into=True):
            if 'dxdt' in dxdt.name:
                dxdt.setlb(-300)
                dxdt.setub(300)

        SolverFactory('gdpopt.ldsda').solve(
            model,
            direction_norm='L2',
            minlp_solver='gams',
            minlp_solver_args=dict(solver='ipopth'),
            time_limit=100,
        )
        self.assertAlmostEqual(value(model.obj), -23.305325, places=4)


if __name__ == '__main__':
    unittest.main()
