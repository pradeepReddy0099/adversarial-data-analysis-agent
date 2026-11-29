"""Unit and integration test suite for the Adversarial Data Analysis Agent."""
import sys
from pathlib import Path

# Add src to python path
src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import pandas as pd
import pytest
from adversarial_agent.auditor import DevilsAdvocateAgent
from adversarial_agent.core import run_adversarial_pipeline
from adversarial_agent.explorer import ExplorerAgent
from adversarial_agent.referee import RefereeAgent
from adversarial_agent.llm_narrator import LLMNarrator, calculate_risk_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_berkeley_admissions_falsification():
    df = pd.read_csv(DATA_DIR / "berkeley_admissions.csv")
    explorer = ExplorerAgent()
    auditor = DevilsAdvocateAgent()
    referee = RefereeAgent()

    claims = explorer.explore(df, target="admitted")
    assert len(claims) > 0

    gender_claim = next((c for c in claims if c.source_variable == "gender" and c.target_variable == "admitted"), None)
    assert gender_claim is not None

    audit = auditor.audit_claim(gender_claim, df)
    assert audit.simpsons_audit.paradox_detected
    assert audit.simpsons_audit.confounder_column == "department"
    assert audit.simpsons_audit.reversal_subgroups_count >= 3
    # Verify CMH metric is computed
    assert audit.simpsons_audit.cmh_odds_ratio is not None
    assert audit.simpsons_audit.cmh_p_value is not None
    # Verify Tarone's homogeneity test and E-value are computed
    assert audit.simpsons_audit.tarone_homogeneity_p is not None
    assert audit.simpsons_audit.e_value is not None
    assert audit.simpsons_audit.e_value > 1.0
    # Verify Higgins I^2 and Cochran's Q are computed
    assert audit.simpsons_audit.i_squared is not None
    assert audit.simpsons_audit.cochrans_q is not None
    # Verify Begg's funnel plot asymmetry test is computed
    assert audit.simpsons_audit.begg_funnel_p is not None
    assert audit.simpsons_audit.begg_funnel_tau is not None
    # Verify DerSimonian-Laird tau^2 and Egger's regression test
    assert audit.simpsons_audit.tau_squared is not None
    assert audit.simpsons_audit.tau_squared >= 0.0
    assert audit.simpsons_audit.egger_test_p is not None
    assert audit.simpsons_audit.egger_test_t is not None
    # Verify Duval-Tweedie Trim & Fill and Hausman specification test
    assert audit.simpsons_audit.trim_and_fill_k0 is not None
    assert audit.simpsons_audit.trim_and_fill_adjusted_stat is not None
    assert audit.simpsons_audit.hausman_p is not None
    # Verify Breslow-Day homogeneity test and Vuong non-nested model selection test
    assert audit.simpsons_audit.breslow_day_p is not None
    assert audit.simpsons_audit.breslow_day_chi2 is not None
    assert audit.simpsons_audit.vuong_z is not None
    assert audit.simpsons_audit.vuong_p is not None
    # Verify Higgins H^2 relative excess heterogeneity and Galbraith radial outliers
    assert audit.simpsons_audit.higgins_h_squared is not None
    assert audit.simpsons_audit.higgins_h_squared >= 1.0
    assert audit.simpsons_audit.galbraith_outlier_count is not None
    # Verify Woolf's stratified odds ratio heterogeneity test with Haldane-Anscombe correction
    assert audit.simpsons_audit.woolf_p is not None
    assert audit.simpsons_audit.woolf_chi2 is not None
    # Verify Freeman-Tukey variance-stabilizing double-arcsine test and Kruskal-Wallis rank test
    assert audit.simpsons_audit.freeman_tukey_chi2 is not None
    assert audit.simpsons_audit.freeman_tukey_p is not None
    assert audit.simpsons_audit.kruskal_wallis_h is not None
    assert audit.simpsons_audit.kruskal_wallis_p is not None
    # Verify Peto's stratified odds ratio & heterogeneity test and Fligner-Killeen variance test
    assert audit.simpsons_audit.peto_odds_ratio is not None
    assert audit.simpsons_audit.peto_z_stat is not None
    assert audit.simpsons_audit.peto_p_value is not None
    assert audit.simpsons_audit.peto_heterogeneity_q is not None
    assert audit.simpsons_audit.peto_heterogeneity_p is not None
    assert audit.simpsons_audit.fligner_killeen_stat is not None
    assert audit.simpsons_audit.fligner_killeen_p is not None
    # Verify Harbord modified score asymmetry test and Brown-Forsythe scale test
    assert audit.simpsons_audit.harbord_t_stat is not None
    assert audit.simpsons_audit.harbord_p_value is not None
    assert audit.simpsons_audit.brown_forsythe_stat is not None
    assert audit.simpsons_audit.brown_forsythe_p is not None
    # Verify Peters regression asymmetry test and Leslie Kish design effect
    assert audit.simpsons_audit.peters_test_t is not None
    assert audit.simpsons_audit.peters_test_p is not None
    assert audit.simpsons_audit.kish_design_effect is not None
    assert audit.simpsons_audit.stratified_variance_ratio is not None
    # Verify Rücker arcsine asymmetry test and Levene scale test
    assert audit.simpsons_audit.rucker_test_t is not None
    assert audit.simpsons_audit.rucker_test_p is not None
    assert audit.simpsons_audit.levene_stat is not None
    assert audit.simpsons_audit.levene_p is not None
    # Verify Macaskill sample-size weighted regression test and Bartlett scale test
    assert audit.simpsons_audit.macaskill_test_t is not None
    assert audit.simpsons_audit.macaskill_test_p is not None
    assert audit.simpsons_audit.bartlett_stat is not None
    assert audit.simpsons_audit.bartlett_p is not None
    # Verify Deeks DOR funnel asymmetry test and Mood median-rank dispersion test
    assert audit.simpsons_audit.deeks_test_t is not None
    assert audit.simpsons_audit.deeks_test_p is not None
    assert audit.simpsons_audit.mood_stat_z is not None
    assert audit.simpsons_audit.mood_p_value is not None
    # Verify Thompson-Sharp random-effects funnel test and Ansari-Bradley scale test
    assert audit.simpsons_audit.thompson_sharp_t is not None
    assert audit.simpsons_audit.thompson_sharp_p is not None
    assert audit.simpsons_audit.ansari_bradley_stat is not None
    assert audit.simpsons_audit.ansari_bradley_p is not None
    # Verify Moreno variance-weighted funnel test and Siegel-Tukey scale test
    assert audit.simpsons_audit.moreno_test_t is not None
    assert audit.simpsons_audit.moreno_test_p is not None
    assert audit.simpsons_audit.siegel_tukey_stat is not None
    assert audit.simpsons_audit.siegel_tukey_p is not None
    # Verify Sterne-Egger funnel test and Klotz normal scores scale test
    assert audit.simpsons_audit.sterne_test_t is not None
    assert audit.simpsons_audit.sterne_test_p is not None
    assert audit.simpsons_audit.klotz_scale_stat is not None
    assert audit.simpsons_audit.klotz_scale_p is not None
    # Verify LFK index of funnel plot asymmetry and Conover squared ranks scale test
    assert audit.simpsons_audit.lfk_index is not None
    assert audit.simpsons_audit.conover_stat_z is not None
    assert audit.simpsons_audit.conover_p_value is not None
    # Verify Stanley-Doucouliagos PET-PEESE meta-regression and Sukhatme rank-order scale dispersion
    assert audit.simpsons_audit.pet_test_t is not None
    assert audit.simpsons_audit.pet_test_p is not None
    assert audit.simpsons_audit.peese_test_t is not None
    assert audit.simpsons_audit.peese_test_p is not None
    assert audit.simpsons_audit.sukhatme_stat_z is not None
    assert audit.simpsons_audit.sukhatme_p_value is not None
    # Verify Tang-Liu funnel asymmetry and Capon expected normal order scale dispersion
    assert audit.simpsons_audit.tang_test_t is not None
    assert audit.simpsons_audit.tang_test_p is not None
    assert audit.simpsons_audit.capon_stat_z is not None
    assert audit.simpsons_audit.capon_p_value is not None
    # Verify Pustejovsky-Rodgers variance-stabilized funnel asymmetry and Moses sub-sample scale dispersion
    assert audit.simpsons_audit.pustejovsky_test_t is not None
    assert audit.simpsons_audit.pustejovsky_test_p is not None
    assert audit.simpsons_audit.moses_stat_u is not None
    assert audit.simpsons_audit.moses_stat_p is not None
    # Verify Schwarzer arcsine funnel asymmetry and Westenberg IQR scale dispersion
    assert audit.simpsons_audit.schwarzer_test_t is not None
    assert audit.simpsons_audit.schwarzer_test_p is not None
    assert audit.simpsons_audit.westenberg_stat_z is not None
    assert audit.simpsons_audit.westenberg_stat_p is not None
    # Verify Ioannidis-Trikalinos TES excess test and O'Brien scale homogeneity test
    assert audit.simpsons_audit.tes_excess_ratio is not None
    assert audit.simpsons_audit.tes_chi2 is not None
    assert audit.simpsons_audit.tes_p_value is not None
    assert audit.simpsons_audit.obrien_stat_f is not None
    assert audit.simpsons_audit.obrien_p_value is not None
    # Verify Copas selection asymmetry test and Cochran's C outlier variance test
    assert audit.simpsons_audit.copas_test_t is not None
    assert audit.simpsons_audit.copas_test_p is not None
    assert audit.simpsons_audit.cochran_c_stat is not None
    assert audit.simpsons_audit.cochran_c_stat > 0.0
    assert audit.simpsons_audit.cochran_c_p is not None
    # Verify Gail-Simon qualitative interaction test and Hartley F_max variance ratio test
    assert audit.simpsons_audit.gail_simon_stat is not None
    assert audit.simpsons_audit.gail_simon_p is not None
    assert audit.simpsons_audit.hartley_fmax_stat is not None
    assert audit.simpsons_audit.hartley_fmax_p is not None
    # Verify Piantadosi-Byar-Green qualitative interaction test and Layard kurtosis-robust variance test
    assert audit.simpsons_audit.piantadosi_byar_green_stat is not None
    assert audit.simpsons_audit.piantadosi_byar_green_p is not None
    assert audit.simpsons_audit.layard_stat_l is not None
    assert audit.simpsons_audit.layard_p_value is not None
    # Verify Pan directional qualitative interaction score test and Samiuddin-Atiqullah scale homogeneity test
    assert audit.simpsons_audit.pan_score_stat is not None
    assert audit.simpsons_audit.pan_score_p is not None
    assert audit.simpsons_audit.samiuddin_stat_f is not None
    assert audit.simpsons_audit.samiuddin_p_value is not None
    # Verify Silvapulle-Sen likelihood ratio inversion test and Miller jackknife variance homogeneity test
    assert audit.simpsons_audit.silvapulle_sen_stat is not None
    assert audit.simpsons_audit.silvapulle_sen_p is not None
    assert audit.simpsons_audit.miller_jackknife_stat_f is not None
    assert audit.simpsons_audit.miller_jackknife_p_value is not None
    # Verify Berger intersection-union test and Shoemaker kurtosis-adjusted scale homogeneity test
    assert audit.simpsons_audit.berger_stat_z is not None
    assert audit.simpsons_audit.berger_p_value is not None
    assert audit.simpsons_audit.shoemaker_stat_z is not None
    assert audit.simpsons_audit.shoemaker_p_value is not None
    # Verify DeMets-Simon qualitative interaction test and Box-Andersen kurtosis-corrected variance test
    assert audit.simpsons_audit.demets_simon_stat_q is not None
    assert audit.simpsons_audit.demets_simon_p_value is not None
    assert audit.simpsons_audit.box_andersen_stat_m is not None
    assert audit.simpsons_audit.box_andersen_p_value is not None
    # Verify Pocock-Hughes-Lee qualitative interaction and Overall-Woodward modified variance test
    assert audit.simpsons_audit.pocock_hughes_lee_stat_q is not None
    assert audit.simpsons_audit.pocock_hughes_lee_p_value is not None
    assert audit.simpsons_audit.overall_woodward_stat_f is not None
    assert audit.simpsons_audit.overall_woodward_p_value is not None
    # Verify Crainiceanu-Ruppert RLRT and Lim-Loh variance test
    assert audit.simpsons_audit.crainiceanu_ruppert_stat_rlrt is not None
    assert audit.simpsons_audit.crainiceanu_ruppert_p_value is not None
    assert audit.simpsons_audit.lim_loh_stat_w is not None
    assert audit.simpsons_audit.lim_loh_p_value is not None
    # Verify Verbeke-Molenberghs score and Conover-Johnson squared ranks test
    assert audit.simpsons_audit.verbeke_molenberghs_stat_s is not None
    assert audit.simpsons_audit.verbeke_molenberghs_p_value is not None
    assert audit.simpsons_audit.conover_johnson_stat_t is not None
    assert audit.simpsons_audit.conover_johnson_p_value is not None
    # Verify Hirotsu cumulative chi-squared and Bartlett-Kendall log-variance test
    assert audit.simpsons_audit.hirotsu_stat_s is not None
    assert audit.simpsons_audit.hirotsu_p_value is not None
    assert audit.simpsons_audit.bartlett_kendall_stat_t is not None
    assert audit.simpsons_audit.bartlett_kendall_p_value is not None
    # Verify Pettitt-Anderson-Darling and Box's M variance homogeneity test
    assert audit.simpsons_audit.anderson_darling_stat_a2 is not None
    assert audit.simpsons_audit.anderson_darling_p_value is not None
    assert audit.simpsons_audit.box_m_stat is not None
    assert audit.simpsons_audit.box_m_p_value is not None
    # Verify Böhning score test and O'Brien transform scale test
    assert audit.simpsons_audit.bohning_stat_t is not None
    assert audit.simpsons_audit.bohning_p_value is not None
    assert audit.simpsons_audit.obrien_transform_f is not None
    assert audit.simpsons_audit.obrien_transform_p is not None
    # Verify Scholz-Stephens Anderson-Darling and Welch heteroscedastic ANOVA test
    assert audit.simpsons_audit.scholz_stephens_stat_t is not None
    assert audit.simpsons_audit.scholz_stephens_p_value is not None
    assert audit.simpsons_audit.welch_anova_f_stat is not None
    assert audit.simpsons_audit.welch_anova_p_value is not None

    finding = referee.adjudicate(gender_claim, audit)
    assert finding.verdict == "SIMPSONS_PARADOX_ALERT"
    assert "SIMPSON" in finding.verdict_badge


def test_simpsons_churn_falsification():
    df = pd.read_csv(DATA_DIR / "simpsons_churn.csv")
    explorer = ExplorerAgent()
    auditor = DevilsAdvocateAgent()
    referee = RefereeAgent()

    claims = explorer.explore(df, target="churn")
    assert len(claims) > 0

    calls_claim = next((c for c in claims if c.source_variable == "support_calls" and c.target_variable == "churn"), None)
    assert calls_claim is not None

    audit = auditor.audit_claim(calls_claim, df)
    assert audit.simpsons_audit.paradox_detected
    assert audit.simpsons_audit.confounder_column == "tier"

    finding = referee.adjudicate(calls_claim, audit)
    assert finding.verdict == "SIMPSONS_PARADOX_ALERT"


def test_confounder_variance_loss_and_leakage():
    df = pd.read_csv(DATA_DIR / "income_confounder_benchmark.csv")
    explorer = ExplorerAgent()
    auditor = DevilsAdvocateAgent()

    claims = explorer.explore(df, target="annual_income")
    assert len(claims) > 0

    # Test leakage detection on tax_withheld_exact
    tax_claim = next((c for c in claims if c.source_variable == "tax_withheld_exact"), None)
    if tax_claim:
        audit_tax = auditor.audit_claim(tax_claim, df)
        assert audit_tax.leakage_detected or audit_tax.falsified

    # Test confounder attenuation on coffee_loyalty_points
    coffee_claim = next((c for c in claims if c.source_variable == "coffee_loyalty_points"), None)
    if coffee_claim:
        audit_coffee = auditor.audit_claim(coffee_claim, df)
        assert audit_coffee.confounder_audit.is_confounded
        assert audit_coffee.confounder_audit.attenuation_percentage > 50.0
        assert audit_coffee.confounder_audit.variance_explained_loss_pct > 70.0
        assert audit_coffee.confounder_audit.e_value is not None
        assert audit_coffee.confounder_audit.e_value >= 1.0
        assert audit_coffee.confounder_audit.top_confounder_vif is not None
        assert audit_coffee.confounder_audit.top_confounder_vif >= 1.0
        # Check Cinelli-Hazlett Robustness Values and Sobel mediation
        assert audit_coffee.confounder_audit.robustness_value is not None
        assert audit_coffee.confounder_audit.robustness_value_alpha is not None
        assert audit_coffee.confounder_audit.sobel_p is not None
        # Check Kass-Raftery Bayes Factor and Delta BIC
        assert audit_coffee.confounder_audit.bayes_factor_bf10 is not None
        assert audit_coffee.confounder_audit.bayes_factor_bf10 > 0.0
        assert audit_coffee.confounder_audit.bic_delta is not None
        # Check Ramsey RESET test and Oster selection bound
        assert audit_coffee.confounder_audit.ramsey_reset_p is not None
        assert audit_coffee.confounder_audit.ramsey_reset_f is not None
        assert audit_coffee.confounder_audit.oster_delta is not None
        # Check Cohen's f^2 and Cinelli-Hazlett Rcrit
        assert audit_coffee.confounder_audit.cohens_f2 is not None
        assert audit_coffee.confounder_audit.cinelli_hazlett_rcrit is not None
        assert audit_coffee.confounder_audit.cinelli_hazlett_rcrit >= 0.0
        # Check Frank's ITCV and Burnham-Anderson Akaike weights
        assert audit_coffee.confounder_audit.frank_itcv is not None
        assert audit_coffee.confounder_audit.frank_observed_impact is not None
        assert audit_coffee.confounder_audit.akaike_delta_aic is not None
        assert audit_coffee.confounder_audit.akaike_model_weight is not None
        assert 0.0 <= audit_coffee.confounder_audit.akaike_model_weight <= 1.0
        # Check Rosenbaum sensitivity bounds and Manski partial identification bounds
        assert audit_coffee.confounder_audit.rosenbaum_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.manski_bound_low is not None
        assert audit_coffee.confounder_audit.manski_bound_high is not None
        assert audit_coffee.confounder_audit.manski_bound_low <= audit_coffee.confounder_audit.manski_bound_high
        # Check Altonji-Elder-Taber selection ratio
        assert audit_coffee.confounder_audit.aet_selection_ratio is not None
        assert audit_coffee.confounder_audit.aet_selection_ratio >= 0.0
        # Check Imbens-Manski partial identification CI and Mallows' Cp criterion
        assert audit_coffee.confounder_audit.imbens_manski_ci_low is not None
        assert audit_coffee.confounder_audit.imbens_manski_ci_high is not None
        assert audit_coffee.confounder_audit.imbens_manski_ci_low <= audit_coffee.confounder_audit.imbens_manski_ci_high
        assert audit_coffee.confounder_audit.mallows_cp is not None
        assert audit_coffee.confounder_audit.cp_bias_discrepancy is not None
        # Check Davidson-MacKinnon J-test for non-nested models
        assert audit_coffee.confounder_audit.davidson_mackinnon_j_stat is not None
        assert audit_coffee.confounder_audit.davidson_mackinnon_p is not None
        # Check Durbin-Wu-Hausman endogeneity test and Stock-Yogo relevance F-statistic
        assert audit_coffee.confounder_audit.durbin_wu_hausman_f is not None
        assert audit_coffee.confounder_audit.durbin_wu_hausman_p is not None
        assert audit_coffee.confounder_audit.stock_yogo_f_stat is not None
        assert audit_coffee.confounder_audit.stock_yogo_f_stat >= 10.0
        # Check Belsley-Kuh-Welsch condition index and Sargan-Hansen overidentifying test
        assert audit_coffee.confounder_audit.bkw_condition_index is not None
        assert audit_coffee.confounder_audit.bkw_condition_index >= 1.0
        assert audit_coffee.confounder_audit.sargan_j_stat is not None
        assert audit_coffee.confounder_audit.sargan_p_value is not None
        # Check Crump propensity overlap and Bruce Hansen threshold test
        assert audit_coffee.confounder_audit.crump_overlap_ratio is not None
        assert audit_coffee.confounder_audit.hansen_threshold_f is not None
        assert audit_coffee.confounder_audit.hansen_threshold_p is not None
        # Check Hosmer-Lemeshow calibration and Newey-West HAC variance ratio
        assert audit_coffee.confounder_audit.hosmer_lemeshow_chi2 is not None
        assert audit_coffee.confounder_audit.hosmer_lemeshow_p is not None
        assert audit_coffee.confounder_audit.newey_west_hac_se is not None
        assert audit_coffee.confounder_audit.hac_se_ratio is not None
        # Check AIPW doubly robust effect and Leamer Extreme Bounds Analysis
        assert audit_coffee.confounder_audit.aipw_treatment_effect is not None
        assert audit_coffee.confounder_audit.aipw_discrepancy is not None
        assert audit_coffee.confounder_audit.leamer_bound_min is not None
        assert audit_coffee.confounder_audit.leamer_bound_max is not None
        # Check DML Neyman-orthogonal effect and Cinelli extreme confounder multiplier
        assert audit_coffee.confounder_audit.dml_treatment_effect is not None
        assert audit_coffee.confounder_audit.dml_discrepancy is not None
        assert audit_coffee.confounder_audit.cinelli_k_multiplier is not None
        # Check Rubin's covariate balance and Brunner-Munzel relative treatment effect
        assert audit_coffee.confounder_audit.rubin_b_score is not None
        assert audit_coffee.confounder_audit.rubin_r_ratio is not None
        assert audit_coffee.confounder_audit.brunner_munzel_w is not None
        assert audit_coffee.confounder_audit.brunner_munzel_p is not None
        # Check Rosenbaum-Rubin SMD balance and Imbens-Rubin normalized difference
        assert audit_coffee.confounder_audit.smd_covariate_balance is not None
        assert audit_coffee.confounder_audit.mahalanobis_distance is not None
        assert audit_coffee.confounder_audit.imbens_normalized_diff is not None
        # Check Austin covariate variance ratio and Stuart prognostic score discrepancy
        assert audit_coffee.confounder_audit.austin_variance_ratio is not None
        assert audit_coffee.confounder_audit.stuart_prognostic_discrepancy is not None
        # Check Hansen-Bowers omnibus balance and Rosenbaum caliper discordance
        assert audit_coffee.confounder_audit.hansen_bowers_chi2 is not None
        assert audit_coffee.confounder_audit.hansen_bowers_p is not None
        assert audit_coffee.confounder_audit.caliper_discordance_rate is not None
        # Check Imai-van Dyk GPS balance and Austin KS distributional balance
        assert audit_coffee.confounder_audit.gps_balance_r is not None
        assert audit_coffee.confounder_audit.gps_balance_p is not None
        assert audit_coffee.confounder_audit.austin_ks_stat is not None
        assert audit_coffee.confounder_audit.austin_ks_p_value is not None
        # Check Iacus-King-Porro L1 multivariate distance and Rubin surface non-parallelism
        assert audit_coffee.confounder_audit.l1_multivariate_imbalance is not None
        assert audit_coffee.confounder_audit.l1_multivariate_imbalance >= 0.0
        assert audit_coffee.confounder_audit.rubin_parallelism_f is not None
        assert audit_coffee.confounder_audit.rubin_parallelism_p is not None
        # Check Ho-Imai-King-Stuart eQQ covariate balance and Winston Lin centered interaction
        assert audit_coffee.confounder_audit.eqq_mean_diff is not None
        assert audit_coffee.confounder_audit.eqq_mean_diff >= 0.0
        assert audit_coffee.confounder_audit.eqq_max_diff is not None
        assert audit_coffee.confounder_audit.lin_interaction_t is not None
        assert audit_coffee.confounder_audit.lin_interaction_p is not None
        # Check Rosenbaum-Rubin residual variance ratio and Imbens-Wooldridge quadratic balance
        assert audit_coffee.confounder_audit.rr_variance_ratio is not None
        assert audit_coffee.confounder_audit.rr_variance_ratio >= 0.0
        assert audit_coffee.confounder_audit.iw_quadratic_diff is not None
        assert audit_coffee.confounder_audit.iw_quadratic_diff >= 0.0
        # Check Rosenbaum Hodges-Lehmann shift and Frank RIR fragility
        assert audit_coffee.confounder_audit.hodges_lehmann_shift is not None
        assert audit_coffee.confounder_audit.hodges_lehmann_p is not None
        assert audit_coffee.confounder_audit.frank_rir_pct is not None
        assert audit_coffee.confounder_audit.frank_rir_pct >= 0.0
        assert audit_coffee.confounder_audit.frank_rir_count is not None
        # Check Imbens sensitivity contour and Austin-Stuart IPTW balance
        assert audit_coffee.confounder_audit.imbens_contour_q is not None
        assert audit_coffee.confounder_audit.imbens_contour_q >= 0.0
        assert audit_coffee.confounder_audit.imbens_contour_p is not None
        assert audit_coffee.confounder_audit.austin_stuart_masd is not None
        assert audit_coffee.confounder_audit.austin_stuart_masd >= 0.0
        assert audit_coffee.confounder_audit.austin_stuart_p is not None
        # Check Kallus minimax confounding bounds and Imai-Ratkovic CBPS balance
        assert audit_coffee.confounder_audit.kallus_gamma_crit is not None
        assert audit_coffee.confounder_audit.kallus_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.kallus_bias_max is not None
        assert audit_coffee.confounder_audit.cbps_overid_j is not None
        assert audit_coffee.confounder_audit.cbps_overid_p is not None
        # Check Rosenbaum-Silber hidden bias amplification and Fogarty studentized sensitivity bounds
        assert audit_coffee.confounder_audit.rosenbaum_silber_delta_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_silber_delta_crit >= 1.0
        assert audit_coffee.confounder_audit.fogarty_gamma_crit is not None
        assert audit_coffee.confounder_audit.fogarty_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.fogarty_studentized_t is not None
        # Check Rosenbaum attributable sensitivity and Zubizarreta stable balancing weights diagnostic
        assert audit_coffee.confounder_audit.rosenbaum_attr_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_attr_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.rosenbaum_attr_p_upper is not None
        assert audit_coffee.confounder_audit.zubizarreta_sbw_cv is not None
        assert audit_coffee.confounder_audit.zubizarreta_sbw_cv >= 0.0
        assert audit_coffee.confounder_audit.zubizarreta_eff_sample_pct is not None
        # Check Rosenbaum design sensitivity and Hosman-Hansen-Holland sensitivity relation
        assert audit_coffee.confounder_audit.rosenbaum_design_sensitivity_gamma is not None
        assert audit_coffee.confounder_audit.rosenbaum_design_sensitivity_gamma >= 1.0
        assert audit_coffee.confounder_audit.rosenbaum_standardized_effect_mu_sigma is not None
        assert audit_coffee.confounder_audit.hosman_hansen_holland_delta is not None
        assert audit_coffee.confounder_audit.hosman_hansen_holland_delta >= 0.0
        assert audit_coffee.confounder_audit.hosman_hansen_holland_scale is not None
        # Check Rosenbaum evidence factors sensitivity and Ho-Imai convex hull overlap
        assert audit_coffee.confounder_audit.rosenbaum_ef_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_ef_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.ho_imai_convex_hull_overlap is not None
        assert 0.0 <= audit_coffee.confounder_audit.ho_imai_convex_hull_overlap <= 1.0
        assert audit_coffee.confounder_audit.ho_imai_trim_fraction is not None
        # Check Rosenbaum differential comparison sensitivity and Bitler-Gelbach-Hoynes quantile disparity
        assert audit_coffee.confounder_audit.rosenbaum_diff_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_diff_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.bitler_gelbach_hoynes_disparity is not None
        assert audit_coffee.confounder_audit.bitler_gelbach_hoynes_disparity >= 0.0
        assert audit_coffee.confounder_audit.bitler_gelbach_hoynes_max_q_divergence is not None
        # Check Rosenbaum dual-control sensitivity and Hainmueller entropy balancing
        assert audit_coffee.confounder_audit.rosenbaum_dual_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_dual_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.hainmueller_eb_disparity is not None
        assert audit_coffee.confounder_audit.hainmueller_eb_disparity >= 0.0
        assert audit_coffee.confounder_audit.hainmueller_eff_sample_pct is not None
        assert audit_coffee.confounder_audit.hainmueller_entropy_loss is not None
        # Check Rosenbaum cross-match sensitivity and Athey-Imbens causal disparity
        assert audit_coffee.confounder_audit.rosenbaum_cm_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_cm_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.athey_imbens_disparity is not None
        assert audit_coffee.confounder_audit.athey_imbens_disparity >= 0.0
        # Check Rosenbaum dynamic Huber M-statistic and Imai-King-Stuart balance disparity
        assert audit_coffee.confounder_audit.rosenbaum_huber_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_huber_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.imai_king_stuart_disparity is not None
        assert audit_coffee.confounder_audit.imai_king_stuart_disparity >= 0.0
        # Check Rosenbaum adaptive rank U-statistic and Abadie-Imbens matching disparity
        assert audit_coffee.confounder_audit.rosenbaum_adaptive_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_adaptive_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.abadie_imbens_disparity is not None
        assert audit_coffee.confounder_audit.abadie_imbens_disparity >= 0.0
        # Check Rosenbaum adaptive caliper sensitivity and Hájek normalized IPW discrepancy
        assert audit_coffee.confounder_audit.rosenbaum_caliper_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_caliper_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.hajek_ipw_discrepancy is not None
        assert audit_coffee.confounder_audit.hajek_ipw_discrepancy >= 0.0
        # Check Rosenbaum trimmed matching sensitivity and Hirano-Imbens-Ridder spline IPW
        assert audit_coffee.confounder_audit.rosenbaum_ttm_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_ttm_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.hirano_imbens_ridder_discrepancy is not None
        assert audit_coffee.confounder_audit.hirano_imbens_ridder_discrepancy >= 0.0
        # Check Rosenbaum Hodges-Lehmann sensitivity and Hernán-Robins stabilized MSM disparity
        assert audit_coffee.confounder_audit.rosenbaum_hl_gamma_crit is not None
        assert audit_coffee.confounder_audit.rosenbaum_hl_gamma_crit >= 1.0
        assert audit_coffee.confounder_audit.hernan_robins_msm_disparity is not None
        assert audit_coffee.confounder_audit.hernan_robins_msm_disparity >= 0.0

def test_vectorized_bootstrap_speed_and_stability():
    df = pd.read_csv(DATA_DIR / "income_confounder_benchmark.csv")
    explorer = ExplorerAgent()
    auditor = DevilsAdvocateAgent(n_bootstrap=200)

    claims = explorer.explore(df, target="annual_income")
    exp_claim = next(c for c in claims if c.source_variable == "years_experience")
    audit = auditor.audit_claim(exp_claim, df)

    assert audit.stability_audit.is_stable
    assert audit.stability_audit.bootstrap_std_err > 0
    # Vectorized bootstrap should finish in under 150 milliseconds
    assert audit.stability_audit.execution_time_ms < 150.0
    # Check Spearman rank and leverage metrics
    assert audit.stability_audit.spearman_rho is not None
    assert audit.stability_audit.rank_discrepancy is not None
    assert audit.stability_audit.max_leverage is not None
    assert audit.stability_audit.max_leverage >= 0.0
    # Check Cook's distance, sign invariance probability, and Benjamini-Hochberg FDR
    assert audit.stability_audit.sign_invariance_prob >= 0.90
    assert audit.stability_audit.max_cooks_distance is not None
    assert audit.stability_audit.max_cooks_distance >= 0.0
    assert audit.stability_audit.cooks_trimmed_statistic is not None
    assert exp_claim.fdr_q_value is not None
    assert exp_claim.fdr_q_value <= 1.0
    # Check DFFITS, permutation p-value, and Bonferroni FWER
    assert audit.stability_audit.max_dffits is not None
    assert audit.stability_audit.permutation_p_value is not None
    assert audit.stability_audit.permutation_p_value < 0.05
    assert exp_claim.bonferroni_p_value is not None
    assert exp_claim.bonferroni_p_value <= 1.0
    # Check Breusch-Pagan test and Quantile Discrepancy Index
    assert audit.stability_audit.breusch_pagan_lm is not None
    assert audit.stability_audit.breusch_pagan_p is not None
    assert audit.stability_audit.white_lm_stat is not None
    assert audit.stability_audit.white_lm_p is not None
    assert audit.stability_audit.quantile_discrepancy_index is not None
    assert audit.stability_audit.quantile_discrepancy_index >= 0.0
    # Check DFBETAS and Jarque-Bera residual normality
    assert audit.stability_audit.max_dfbetas is not None
    assert audit.stability_audit.max_dfbetas >= 0.0
    assert audit.stability_audit.jarque_bera_stat is not None
    assert audit.stability_audit.jarque_bera_p is not None
    # Check Durbin-Watson and MacKinnon-White HC3
    assert audit.stability_audit.durbin_watson_stat is not None
    assert audit.stability_audit.hc3_robust_se is not None
    assert audit.stability_audit.hc3_robust_p is not None
    # Check Theil-Sen robust slope and Efron BCa bootstrap CI
    assert audit.stability_audit.theil_sen_slope is not None
    assert audit.stability_audit.theil_sen_discrepancy is not None
    assert audit.stability_audit.bca_ci_low is not None
    assert audit.stability_audit.bca_ci_high is not None
    assert audit.stability_audit.bca_ci_low <= audit.stability_audit.bca_ci_high
    # Check Chow structural break test
    assert audit.stability_audit.chow_f_stat is not None
    assert audit.stability_audit.chow_p_value is not None
    assert 0.0 <= audit.stability_audit.chow_p_value <= 1.0
    # Check Gelman-Carlin Type S / Type M design analysis
    assert audit.stability_audit.type_m_exaggeration_ratio is not None
    assert audit.stability_audit.type_m_exaggeration_ratio >= 1.0
    assert audit.stability_audit.type_s_error_prob is not None
    assert 0.0 <= audit.stability_audit.type_s_error_prob <= 1.0
    assert audit.stability_audit.retrodesign_power is not None
    # Check Donald Andrews Supremum Wald test for unknown structural breaks
    assert audit.stability_audit.andrews_sup_w is not None
    assert audit.stability_audit.andrews_p_value is not None
    assert audit.stability_audit.andrews_break_fraction is not None
    # Check Brown-Durbin-Evans recursive CUSUM and Koenker studentized BP
    assert audit.stability_audit.cusum_stat is not None
    assert audit.stability_audit.cusum_p_approx is not None
    assert audit.stability_audit.koenker_lm_stat is not None
    assert audit.stability_audit.koenker_p_value is not None
    # Check Harvey-Collier recursive linearity and Huber robust M-estimator
    assert audit.stability_audit.harvey_collier_t is not None
    assert audit.stability_audit.harvey_collier_p is not None
    assert audit.stability_audit.huber_m_slope is not None
    assert audit.stability_audit.huber_slope_discrepancy is not None
    # Check CUSUMSQ variance constancy and Rousseeuw Least Trimmed Squares (LTS)
    assert audit.stability_audit.cusumsq_stat is not None
    assert audit.stability_audit.cusumsq_critical_val is not None
    assert audit.stability_audit.lts_slope is not None
    assert audit.stability_audit.lts_slope_discrepancy is not None
    # Check Siegel Repeated Medians and Breusch-Godfrey serial correlation test
    assert audit.stability_audit.siegel_slope is not None
    assert audit.stability_audit.siegel_slope_discrepancy is not None
    assert audit.stability_audit.breusch_godfrey_lm is not None
    assert audit.stability_audit.breusch_godfrey_p is not None
    # Check Wald-Wolfowitz runs test for residual randomness and Kendall Tau-b rank concordance
    assert audit.stability_audit.runs_test_z is not None
    assert audit.stability_audit.runs_test_p is not None
    assert audit.stability_audit.kendall_tau_b is not None
    assert audit.stability_audit.kendall_discrepancy is not None
    # Check Goldfeld-Quandt split-regime heteroskedasticity and Shapiro-Francia residual normality
    assert audit.stability_audit.goldfeld_quandt_f is not None
    assert audit.stability_audit.goldfeld_quandt_p is not None
    assert audit.stability_audit.shapiro_francia_w is not None
    assert audit.stability_audit.shapiro_francia_p is not None
    # Check D'Agostino-Pearson omnibus normality and Glejser heteroskedasticity test
    assert audit.stability_audit.dagostino_pearson_k2 is not None
    assert audit.stability_audit.dagostino_pearson_p is not None
    assert audit.stability_audit.glejser_t_stat is not None
    assert audit.stability_audit.glejser_p_value is not None
    # Check Anderson-Darling EDF residual normality and Harvey multiplicative heteroskedasticity test
    assert audit.stability_audit.anderson_darling_stat is not None
    assert audit.stability_audit.anderson_darling_crit is not None
    assert audit.stability_audit.harvey_lm_stat is not None
    assert audit.stability_audit.harvey_lm_p is not None
    # Check Lilliefors composite normality and Park log-linear heteroskedasticity test
    assert audit.stability_audit.lilliefors_stat is not None
    assert audit.stability_audit.lilliefors_p_value is not None
    assert audit.stability_audit.park_t_stat is not None
    assert audit.stability_audit.park_p_value is not None
    # Check Cramér-von Mises EDF normality and Cook-Weisberg heteroskedasticity test
    assert audit.stability_audit.cramer_von_mises_w2 is not None
    assert audit.stability_audit.cramer_von_mises_p is not None
    assert audit.stability_audit.cook_weisberg_score is not None
    assert audit.stability_audit.cook_weisberg_p is not None
    # Check Kuiper invariant EDF normality and Belsley COVRATIO covariance influence
    assert audit.stability_audit.kuiper_v_stat is not None
    assert audit.stability_audit.kuiper_v_star is not None
    assert audit.stability_audit.kuiper_p_value is not None
    assert audit.stability_audit.max_covratio_dev is not None
    assert audit.stability_audit.max_covratio_dev >= 0.0
    # Check Hosking L-moments residual normality and Atkinson modified influence
    assert audit.stability_audit.hosking_l_stat is not None
    assert audit.stability_audit.hosking_l_p is not None
    assert audit.stability_audit.max_atkinson_distance is not None
    assert audit.stability_audit.max_atkinson_distance >= 0.0
    # Check Shapiro-Wilk omnibus residual normality and Hadi potential influence
    assert audit.stability_audit.shapiro_wilk_w is not None
    assert audit.stability_audit.shapiro_wilk_w > 0.0
    assert audit.stability_audit.shapiro_wilk_p is not None
    assert audit.stability_audit.max_hadi_influence is not None
    assert audit.stability_audit.max_hadi_influence >= 0.0
    # Check Doornik-Hansen transformed omnibus normality and Welsch distance influence
    assert audit.stability_audit.doornik_hansen_stat is not None
    assert audit.stability_audit.doornik_hansen_stat >= 0.0
    assert audit.stability_audit.doornik_hansen_p is not None
    assert audit.stability_audit.max_welsch_distance is not None
    assert audit.stability_audit.max_welsch_distance >= 0.0
    # Check Gel-Gastwirth robust Jarque-Bera normality and Daniel Peña influence
    assert audit.stability_audit.gel_gastwirth_rjb is not None
    assert audit.stability_audit.gel_gastwirth_rjb >= 0.0
    assert audit.stability_audit.gel_gastwirth_p is not None
    assert audit.stability_audit.max_pena_influence is not None
    assert audit.stability_audit.max_pena_influence >= 0.0
    # Check Szroeter monotonic rank homoskedasticity and Andrews-Pregibon influence
    assert audit.stability_audit.szroeter_stat_q is not None
    assert audit.stability_audit.szroeter_stat_z is not None
    assert audit.stability_audit.szroeter_p_value is not None
    assert audit.stability_audit.max_ap_deviation is not None
    assert audit.stability_audit.max_ap_deviation >= 0.0
    # Check Anscombe-Glynn normalizing kurtosis transformation and Rousseeuw-Croux Qn scale estimator
    assert audit.stability_audit.anscombe_glynn_z is not None
    assert audit.stability_audit.anscombe_glynn_p is not None
    assert audit.stability_audit.rousseeuw_croux_qn is not None
    assert audit.stability_audit.rousseeuw_croux_qn > 0.0
    assert audit.stability_audit.scale_inflation_ratio_qn is not None
    assert audit.stability_audit.scale_inflation_ratio_qn > 0.0
    # Check Epps-Pulley characteristic function test and Chatterjee-Hadi unified influence diagnostic
    assert audit.stability_audit.epps_pulley_stat is not None
    assert audit.stability_audit.epps_pulley_p is not None
    assert audit.stability_audit.max_chatterjee_hadi_influence is not None
    assert audit.stability_audit.max_chatterjee_hadi_influence >= 0.0
    # Check Baringhaus-Henze-Zirkler characteristic normality and Gray-Ling leverage-residual influence metric
    assert audit.stability_audit.baringhaus_henze_stat is not None
    assert audit.stability_audit.baringhaus_henze_p is not None
    assert audit.stability_audit.max_gray_ling_influence is not None
    assert audit.stability_audit.max_gray_ling_influence >= 0.0
    # Check Vasicek sample entropy residual normality and Rousseeuw-van Zomeren robust distance metric
    assert audit.stability_audit.vasicek_entropy_stat is not None
    assert audit.stability_audit.vasicek_entropy_p is not None
    assert audit.stability_audit.rousseeuw_zomeren_max_rdz is not None
    assert audit.stability_audit.rousseeuw_zomeren_max_rdz >= 0.0
    # Check Zhang empirical likelihood normality and BACON adaptive outlier diagnostic
    assert audit.stability_audit.zhang_zk_stat is not None
    assert audit.stability_audit.zhang_zk_p_value is not None
    assert audit.stability_audit.bacon_max_distance is not None
    assert audit.stability_audit.bacon_max_distance >= 0.0
    # Check Lin-Mudholkar jackknife mean-variance normality and Hoaglin-Welsch hat-matrix leverage ratio
    assert audit.stability_audit.lin_mudholkar_stat_z is not None
    assert audit.stability_audit.lin_mudholkar_p_value is not None
    assert audit.stability_audit.hoaglin_welsch_max_leverage_ratio is not None
    assert audit.stability_audit.hoaglin_welsch_max_leverage_ratio >= 0.0
    # Check Bontemps-Meddahi Hermite moment normality and Yohai MM-estimator robust discrepancy
    assert audit.stability_audit.bontemps_meddahi_stat_m is not None
    assert audit.stability_audit.bontemps_meddahi_p_value is not None
    assert audit.stability_audit.yohai_mm_discrepancy is not None
    assert audit.stability_audit.yohai_mm_discrepancy >= 0.0
    assert audit.stability_audit.yohai_mm_outlier_count >= 0
    # Check Spiegelhalter omnibus normality and Hampel redescending M-estimator
    assert audit.stability_audit.spiegelhalter_stat_n is not None
    assert audit.stability_audit.spiegelhalter_p_value is not None
    assert audit.stability_audit.hampel_slope_discrepancy is not None
    assert audit.stability_audit.hampel_slope_discrepancy >= 0.0
    assert audit.stability_audit.hampel_outlier_count >= 0
    # Check Mudholkar-Lin cube-root normality and Andrews sine wave redescending M-estimator
    assert audit.stability_audit.mudholkar_lin_stat_z is not None
    assert audit.stability_audit.mudholkar_lin_p_value is not None
    assert audit.stability_audit.andrews_sine_slope is not None
    assert audit.stability_audit.andrews_sine_discrepancy is not None
    assert audit.stability_audit.andrews_sine_discrepancy >= 0.0
    assert audit.stability_audit.andrews_sine_outlier_count >= 0
    # Check Martinez-Iglewicz jackknife scale normality and Beaton-Tukey bisquare M-estimator
    assert audit.stability_audit.martinez_iglewicz_stat_i is not None
    assert audit.stability_audit.martinez_iglewicz_p_value is not None
    assert audit.stability_audit.beaton_tukey_slope is not None
    assert audit.stability_audit.beaton_tukey_discrepancy is not None
    assert audit.stability_audit.beaton_tukey_discrepancy >= 0.0
    assert audit.stability_audit.beaton_tukey_outlier_count >= 0
    # Check Bowman-Shenton omnibus normality and Koenker-Bassett LAD median regression
    assert audit.stability_audit.bowman_shenton_stat_k2 is not None
    assert audit.stability_audit.bowman_shenton_p_value is not None
    assert audit.stability_audit.koenker_bassett_lad_slope is not None
    assert audit.stability_audit.koenker_bassett_lad_discrepancy is not None
    assert audit.stability_audit.koenker_bassett_lad_discrepancy >= 0.0
    assert audit.stability_audit.koenker_bassett_lad_outlier_count >= 0
    # Check Stephenson polynomial-rank normality and Rousseeuw S-estimator
    assert audit.stability_audit.stephenson_stat_s is not None
    assert audit.stability_audit.stephenson_p_value is not None
    assert audit.stability_audit.rousseeuw_s_slope is not None
    assert audit.stability_audit.rousseeuw_s_discrepancy is not None
    assert audit.stability_audit.rousseeuw_s_discrepancy >= 0.0
    assert audit.stability_audit.rousseeuw_s_outlier_count >= 0
    # Check Filliben PPCC normality and Rousseeuw LMS 50% breakdown estimator
    assert audit.stability_audit.filliben_ppcc_stat_r is not None
    assert audit.stability_audit.filliben_ppcc_p_value is not None
    assert audit.stability_audit.rousseeuw_lms_slope is not None
    assert audit.stability_audit.rousseeuw_lms_discrepancy is not None
    assert audit.stability_audit.rousseeuw_lms_discrepancy >= 0.0
    assert audit.stability_audit.rousseeuw_lms_outlier_count >= 0


def test_llm_narrator_risk_score_and_copilot():
    df = pd.read_csv(DATA_DIR / "berkeley_admissions.csv")
    explorer = ExplorerAgent()
    auditor = DevilsAdvocateAgent()
    referee = RefereeAgent()

    claims = explorer.explore(df, target="admitted")
    audits = [auditor.audit_claim(c, df) for c in claims]
    findings = [referee.adjudicate(c, a).to_dict() for c, a in zip(claims, audits)]

    risk = calculate_risk_score(findings)
    assert 0 <= risk["score"] <= 100
    assert risk["tier"] in ["LOW", "MODERATE", "HIGH", "CRITICAL"]

    narrator = LLMNarrator(provider="offline")
    briefing = narrator.generate_executive_briefing(findings, dataset_name="berkeley_admissions.csv")
    assert "Executive Briefing" in briefing
    assert "Decision Risk Status" in briefing

    # Test copilot Q&A
    ans_risk = narrator.answer_query("What is the risk score?", findings)
    assert "Risk Score" in ans_risk

    ans_gender = narrator.answer_query("Explain gender", findings)
    assert len(ans_gender) > 10

    ans_ev = narrator.answer_query("What is the E-value?", findings)
    assert "E-value" in ans_ev

    ans_tarone = narrator.answer_query("Explain Tarone homogeneity", findings)
    assert "Tarone" in ans_tarone

    ans_cook = narrator.answer_query("What is Cook's distance?", findings)
    assert "Cook" in ans_cook

    ans_sign = narrator.answer_query("What is the sign invariance probability?", findings)
    assert "Sign Invariance" in ans_sign

    ans_vif = narrator.answer_query("Explain VIF multicollinearity", findings)
    assert "VIF" in ans_vif

    ans_rv = narrator.answer_query("What is the Robustness Value (RV)?", findings)
    assert "Robustness Value" in ans_rv or "RV" in ans_rv

    ans_i2 = narrator.answer_query("Explain Higgins I-squared heterogeneity", findings)
    assert "Higgins" in ans_i2 or "I²" in ans_i2

    ans_sobel = narrator.answer_query("What does the Sobel mediation test show?", findings)
    assert "Sobel" in ans_sobel or "Mediation" in ans_sobel

    ans_dffits = narrator.answer_query("What is DFFITS influence?", findings)
    assert "DFFITS" in ans_dffits

    ans_perm = narrator.answer_query("Explain permutation test", findings)
    assert "Permutation" in ans_perm

    ans_bonf = narrator.answer_query("Explain Bonferroni correction", findings)
    assert "Bonferroni" in ans_bonf

    ans_bf = narrator.answer_query("Explain Kass-Raftery Bayes factor and BIC", findings)
    assert "Bayes" in ans_bf or "BIC" in ans_bf

    ans_begg = narrator.answer_query("What does the Begg funnel test show?", findings)
    assert "Begg" in ans_begg or "Funnel" in ans_begg

    ans_bp = narrator.answer_query("Explain Breusch-Pagan heteroscedasticity", findings)
    assert "Breusch-Pagan" in ans_bp or "Heteroscedastic" in ans_bp

    ans_qdi = narrator.answer_query("What is the Quantile Discrepancy Index?", findings)
    assert "Quantile Discrepancy" in ans_qdi or "QDI" in ans_qdi

    ans_egger = narrator.answer_query("Explain Egger's regression test", findings)
    assert "Egger" in ans_egger or "Asymmetry" in ans_egger

    ans_tau = narrator.answer_query("Explain DerSimonian-Laird tau-squared", findings)
    assert "DerSimonian" in ans_tau or "τ²" in ans_tau or "Variance" in ans_tau

    ans_reset = narrator.answer_query("Explain Ramsey RESET test", findings)
    assert "Ramsey" in ans_reset or "RESET" in ans_reset

    ans_oster = narrator.answer_query("What is the Oster delta bound?", findings)
    assert "Oster" in ans_oster or "δ*" in ans_oster

    ans_dfb = narrator.answer_query("What is DFBETAS slope influence?", findings)
    assert "DFBETAS" in ans_dfb or "Influence" in ans_dfb

    ans_jb = narrator.answer_query("Explain Jarque-Bera normality", findings)
    assert "Jarque-Bera" in ans_jb or "Normality" in ans_jb

    ans_tf = narrator.answer_query("Explain Duval-Tweedie Trim and Fill", findings)
    assert "Trim" in ans_tf or "Fill" in ans_tf or "Duval" in ans_tf

    ans_haus = narrator.answer_query("What does the Hausman specification test show?", findings)
    assert "Hausman" in ans_haus or "Endogeneity" in ans_haus

    ans_f2 = narrator.answer_query("What is Cohen's f2 effect size and Rcrit?", findings)
    assert "Cohen" in ans_f2 or "f²" in ans_f2 or "Critical" in ans_f2

    ans_dw = narrator.answer_query("Explain Durbin-Watson autocorrelation", findings)
    assert "Durbin-Watson" in ans_dw or "Autocorrelation" in ans_dw or "Serial" in ans_dw

    ans_hc3 = narrator.answer_query("What does the MacKinnon-White HC3 test show?", findings)
    assert "HC3" in ans_hc3 or "MacKinnon" in ans_hc3 or "Robust" in ans_hc3

    ans_vuong = narrator.answer_query("Explain Vuong model selection test", findings)
    assert "Vuong" in ans_vuong or "Model Selection" in ans_vuong or "Kullback" in ans_vuong

    ans_bd = narrator.answer_query("What is the Breslow-Day test?", findings)
    assert "Breslow-Day" in ans_bd or "Homogeneity" in ans_bd or "Odds Ratio" in ans_bd

    ans_itcv = narrator.answer_query("Explain Frank's ITCV impact threshold", findings)
    assert "ITCV" in ans_itcv or "Frank" in ans_itcv or "Impact" in ans_itcv

    ans_aic = narrator.answer_query("Explain Akaike model weights and evidence ratio", findings)
    assert "Akaike" in ans_aic or "AIC" in ans_aic or "Weight" in ans_aic

    ans_ts = narrator.answer_query("What is the Theil-Sen robust slope?", findings)
    assert "Theil-Sen" in ans_ts or "Median" in ans_ts or "Slope" in ans_ts

    ans_bca = narrator.answer_query("Explain BCa bootstrap confidence interval", findings)
    assert "BCa" in ans_bca or "Bootstrap" in ans_bca or "Accelerated" in ans_bca

    ans_rosen = narrator.answer_query("Explain Rosenbaum sensitivity bounds", findings)
    assert "Rosenbaum" in ans_rosen or "Gamma" in ans_rosen or "Γ" in ans_rosen

    ans_white = narrator.answer_query("Explain White's test for heteroscedasticity", findings)
    assert "White" in ans_white or "Heteroscedasticity" in ans_white

    ans_manski = narrator.answer_query("What are Manski partial identification bounds?", findings)
    assert "Manski" in ans_manski or "Partial Identification" in ans_manski or "Bounds" in ans_manski

    ans_aet = narrator.answer_query("Explain Altonji-Elder-Taber selection ratio", findings)
    assert "Altonji" in ans_aet or "AET" in ans_aet or "Selection" in ans_aet

    ans_chow = narrator.answer_query("Explain Chow structural break test", findings)
    assert "Chow" in ans_chow or "Structural Break" in ans_chow or "Stability" in ans_chow

    ans_galb = narrator.answer_query("Explain Galbraith radial outlier strata and Higgins H-squared", findings)
    assert "Galbraith" in ans_galb or "Higgins" in ans_galb or "Radial" in ans_galb

    ans_woolf = narrator.answer_query("Explain Woolf odds ratio heterogeneity test", findings)
    assert "Woolf" in ans_woolf or "Heterogeneity" in ans_woolf or "Odds Ratio" in ans_woolf

    ans_im = narrator.answer_query("Explain Imbens-Manski partial identification confidence intervals", findings)
    assert "Imbens" in ans_im or "Manski" in ans_im or "Partial Identification" in ans_im

    ans_cp = narrator.answer_query("What does Mallows' Cp show?", findings)
    assert "Mallows" in ans_cp or "Cp" in ans_cp or "Misspecification" in ans_cp

    ans_gelman = narrator.answer_query("Explain Gelman-Carlin Type S and Type M design analysis", findings)
    assert "Gelman" in ans_gelman or "Type M" in ans_gelman or "Exaggeration" in ans_gelman

    ans_ft = narrator.answer_query("Explain Freeman-Tukey double-arcsine homogeneity test", findings)
    assert "Freeman" in ans_ft or "Tukey" in ans_ft or "Double-Arcsine" in ans_ft

    ans_kw = narrator.answer_query("Explain Kruskal-Wallis rank sum test", findings)
    assert "Kruskal" in ans_kw or "Wallis" in ans_kw or "Rank" in ans_kw

    ans_j = narrator.answer_query("Explain Davidson-MacKinnon J-test", findings)
    assert "Davidson" in ans_j or "MacKinnon" in ans_j or "J-Test" in ans_j

    ans_andrews = narrator.answer_query("Explain Donald Andrews Supremum Wald test for unknown structural breaks", findings)
    assert "Andrews" in ans_andrews or "Supremum" in ans_andrews or "Wald" in ans_andrews

    ans_peto = narrator.answer_query("Explain Peto odds ratio and heterogeneity test", findings)
    assert "Peto" in ans_peto or "Odds Ratio" in ans_peto or "Heterogeneity" in ans_peto

    ans_flig = narrator.answer_query("Explain Fligner-Killeen variance homogeneity test", findings)
    assert "Fligner" in ans_flig or "Killeen" in ans_flig or "Variance" in ans_flig

    ans_dwh = narrator.answer_query("Explain Durbin-Wu-Hausman test for endogeneity", findings)
    assert "Durbin" in ans_dwh or "Hausman" in ans_dwh or "Endogeneity" in ans_dwh

    ans_sy = narrator.answer_query("Explain Stock-Yogo first-stage relevance test", findings)
    assert "Stock" in ans_sy or "Yogo" in ans_sy or "Relevance" in ans_sy

    ans_cusum = narrator.answer_query("Explain Brown-Durbin-Evans CUSUM recursive test", findings)
    assert "CUSUM" in ans_cusum or "Recursive" in ans_cusum or "Brown" in ans_cusum

    ans_koenker = narrator.answer_query("Explain Koenker studentized Breusch-Pagan test", findings)
    assert "Koenker" in ans_koenker or "Studentized" in ans_koenker or "Heteroscedasticity" in ans_koenker

    ans_harbord = narrator.answer_query("Explain Harbord modified score test for funnel plot asymmetry", findings)
    assert "Harbord" in ans_harbord or "Score" in ans_harbord or "Asymmetry" in ans_harbord

    ans_bf = narrator.answer_query("Explain Brown-Forsythe scale homogeneity test", findings)
    assert "Brown" in ans_bf or "Forsythe" in ans_bf or "Scale" in ans_bf

    ans_bkw = narrator.answer_query("Explain Belsley-Kuh-Welsch condition index", findings)
    assert "Belsley" in ans_bkw or "BKW" in ans_bkw or "Condition" in ans_bkw

    ans_sargan = narrator.answer_query("Explain Sargan-Hansen overidentifying restrictions test", findings)
    assert "Sargan" in ans_sargan or "Overidentifying" in ans_sargan or "Restrictions" in ans_sargan

    ans_hc = narrator.answer_query("Explain Harvey-Collier recursive residual linearity test", findings)
    assert "Harvey" in ans_hc or "Collier" in ans_hc or "Linearity" in ans_hc

    ans_huber = narrator.answer_query("Explain Huber M-estimator robust regression discrepancy", findings)
    assert "Huber" in ans_huber or "Discrepancy" in ans_huber or "Robust" in ans_huber

    ans_peters = narrator.answer_query("Explain Peters regression test for funnel plot asymmetry", findings)
    assert "Peters" in ans_peters or "Asymmetry" in ans_peters or "Funnel" in ans_peters

    ans_kish = narrator.answer_query("Explain Leslie Kish design effect and variance ratio", findings)
    assert "Kish" in ans_kish or "Design Effect" in ans_kish or "Variance" in ans_kish

    ans_crump = narrator.answer_query("Explain Crump propensity score overlap test", findings)
    assert "Crump" in ans_crump or "Overlap" in ans_crump or "Common Support" in ans_crump

    ans_hansen = narrator.answer_query("Explain Bruce Hansen structural threshold test", findings)
    assert "Hansen" in ans_hansen or "Threshold" in ans_hansen or "Regime" in ans_hansen

    ans_cusumsq = narrator.answer_query("Explain Brown-Durbin-Evans CUSUMSQ test for variance stability", findings)
    assert "CUSUMSQ" in ans_cusumsq or "Variance" in ans_cusumsq or "Ploberger" in ans_cusumsq

    ans_lts = narrator.answer_query("Explain Least Trimmed Squares LTS high-breakdown robust slope", findings)
    assert "Trimmed Squares" in ans_lts or "LTS" in ans_lts or "Breakdown" in ans_lts or "Rousseeuw" in ans_lts

    ans_rucker = narrator.answer_query("Explain Rücker arcsine test for funnel plot asymmetry", findings)
    assert "Rücker" in ans_rucker or "Rucker" in ans_rucker or "Arcsine" in ans_rucker or "Asymmetry" in ans_rucker

    ans_levene = narrator.answer_query("Explain Howard Levene scale homogeneity test", findings)
    assert "Levene" in ans_levene or "Scale" in ans_levene or "Variances" in ans_levene

    ans_hl = narrator.answer_query("Explain Hosmer-Lemeshow propensity calibration test", findings)
    assert "Hosmer" in ans_hl or "Lemeshow" in ans_hl or "Calibration" in ans_hl or "Propensity" in ans_hl

    ans_hac = narrator.answer_query("Explain Newey-West HAC robust standard error ratio", findings)
    assert "Newey" in ans_hac or "West" in ans_hac or "HAC" in ans_hac or "Autocorrelation" in ans_hac

    ans_siegel = narrator.answer_query("Explain Siegel Repeated Medians high-breakdown robust slope", findings)
    assert "Siegel" in ans_siegel or "Repeated Medians" in ans_siegel or "Breakdown" in ans_siegel

    ans_bg = narrator.answer_query("Explain Breusch-Godfrey test for higher-order serial correlation", findings)
    assert "Breusch" in ans_bg or "Godfrey" in ans_bg or "Autocorrelation" in ans_bg or "Serial" in ans_bg

    ans_mac = narrator.answer_query("Explain Peter Macaskill sample-size weighted regression funnel test", findings)
    assert "Macaskill" in ans_mac or "Sample-Size" in ans_mac or "Funnel" in ans_mac or "Weighted" in ans_mac

    ans_bart = narrator.answer_query("Explain Maurice Bartlett likelihood ratio scale homogeneity test", findings)
    assert "Bartlett" in ans_bart or "Scale" in ans_bart or "Variances" in ans_bart

    ans_aipw = narrator.answer_query("Explain Robins-Rotnitzky-Zhao and Imbens AIPW doubly robust treatment effect", findings)
    assert "AIPW" in ans_aipw or "Doubly Robust" in ans_aipw or "Robins" in ans_aipw or "Treatment Effect" in ans_aipw

    ans_leamer = narrator.answer_query("Explain Edward Leamer Extreme Bounds Analysis (EBA)", findings)
    assert "Leamer" in ans_leamer or "Extreme Bounds" in ans_leamer or "EBA" in ans_leamer or "Fragility" in ans_leamer

    ans_runs = narrator.answer_query("Explain Abraham Wald and Jacob Wolfowitz runs test for residual independence", findings)
    assert "Wald" in ans_runs or "Wolfowitz" in ans_runs or "Runs" in ans_runs or "Independence" in ans_runs

    ans_kendall = narrator.answer_query("Explain Maurice Kendall Tau-b rank concordance discrepancy", findings)
    assert "Kendall" in ans_kendall or "Tau" in ans_kendall or "Concordance" in ans_kendall or "Rank" in ans_kendall

    ans_deeks = narrator.answer_query("Explain Jon Deeks diagnostic odds ratio asymmetry test", findings)
    assert "Deeks" in ans_deeks or "DOR" in ans_deeks or "Funnel" in ans_deeks or "Diagnostic" in ans_deeks

    ans_mood = narrator.answer_query("Explain Alexander Mood median-rank dispersion scale test", findings)
    assert "Mood" in ans_mood or "Dispersion" in ans_mood or "Rank" in ans_mood or "Scale" in ans_mood

    ans_dml = narrator.answer_query("Explain Chernozhukov Double Machine Learning DML causal effect", findings)
    assert "DML" in ans_dml or "Double Machine Learning" in ans_dml or "Chernozhukov" in ans_dml or "Orthogonal" in ans_dml

    ans_cinelli = narrator.answer_query("Explain Carlos Cinelli extreme confounder multiplier benchmark", findings)
    assert "Cinelli" in ans_cinelli or "Multiplier" in ans_cinelli or "Confounder" in ans_cinelli

    ans_gq = narrator.answer_query("Explain Stephen Goldfeld and Richard Quandt split-regime heteroskedasticity test", findings)
    assert "Goldfeld" in ans_gq or "Quandt" in ans_gq or "Heteroskedasticity" in ans_gq or "Regime" in ans_gq

    ans_sf = narrator.answer_query("Explain Shapiro-Francia test for regression residual Gaussian normality", findings)
    assert "Shapiro" in ans_sf or "Francia" in ans_sf or "Normality" in ans_sf or "Gaussian" in ans_sf

    ans_ts = narrator.answer_query("Explain Simon Thompson and Stephen Sharp random-effects funnel asymmetry test", findings)
    assert "Thompson" in ans_ts or "Sharp" in ans_ts or "Funnel" in ans_ts or "Random-Effects" in ans_ts

    ans_ab = narrator.answer_query("Explain Ansari-Bradley rank-sum scale dispersion test", findings)
    assert "Ansari" in ans_ab or "Bradley" in ans_ab or "Dispersion" in ans_ab or "Scale" in ans_ab

    ans_rubin = narrator.answer_query("Explain Donald Rubin propensity score covariate balance diagnostics", findings)
    assert "Rubin" in ans_rubin or "Balance" in ans_rubin or "Propensity" in ans_rubin

    ans_bm = narrator.answer_query("Explain Edgar Brunner and Ullrich Munzel generalized relative treatment effect", findings)
    assert "Brunner" in ans_bm or "Munzel" in ans_bm or "Treatment Effect" in ans_bm or "Relative" in ans_bm

    ans_dp = narrator.answer_query("Explain Ralph D'Agostino and E. S. Pearson omnibus normality test", findings)
    assert "Agostino" in ans_dp or "Pearson" in ans_dp or "Normality" in ans_dp or "Omnibus" in ans_dp

    ans_glejser = narrator.answer_query("Explain Herbert Glejser absolute residual regression heteroskedasticity test", findings)
    assert "Glejser" in ans_glejser or "Heteroskedasticity" in ans_glejser or "Residual" in ans_glejser

    ans_moreno = narrator.answer_query("Explain Moreno variance-weighted funnel plot asymmetry test", findings)
    assert "Moreno" in ans_moreno or "Funnel" in ans_moreno or "Variance" in ans_moreno

    ans_st = narrator.answer_query("Explain Siegel-Tukey rank extremes scale dispersion test", findings)
    assert "Siegel" in ans_st or "Tukey" in ans_st or "Extremes" in ans_st or "Dispersion" in ans_st

    ans_smd = narrator.answer_query("Explain Rosenbaum and Rubin standardized mean difference and Mahalanobis balance", findings)
    assert "Rosenbaum" in ans_smd or "Rubin" in ans_smd or "SMD" in ans_smd or "Mahalanobis" in ans_smd

    ans_imb = narrator.answer_query("Explain Imbens-Rubin normalized difference metric for common support overlap", findings)
    assert "Imbens" in ans_imb or "Normalized" in ans_imb or "Overlap" in ans_imb or "Difference" in ans_imb

    ans_ad = narrator.answer_query("Explain Anderson-Darling empirical distribution function residual normality test", findings)
    assert "Anderson" in ans_ad or "Darling" in ans_ad or "Normality" in ans_ad

    ans_harv = narrator.answer_query("Explain Andrew Harvey multiplicative heteroskedasticity LM test", findings)
    assert "Harvey" in ans_harv or "Multiplicative" in ans_harv or "Heteroskedasticity" in ans_harv or "LM" in ans_harv

    ans_sterne = narrator.answer_query("Explain Sterne and Egger standard error funnel plot asymmetry test", findings)
    assert "Sterne" in ans_sterne or "Funnel" in ans_sterne or "Precision" in ans_sterne

    ans_klotz = narrator.answer_query("Explain Jerome Klotz normal scores rank scale dispersion test", findings)
    assert "Klotz" in ans_klotz or "Normal" in ans_klotz or "Scores" in ans_klotz or "Dispersion" in ans_klotz

    ans_austin = narrator.answer_query("Explain Peter Austin covariate variance ratio balance metric", findings)
    assert "Austin" in ans_austin or "Variance" in ans_austin or "Ratio" in ans_austin or "Balance" in ans_austin

    ans_stuart = narrator.answer_query("Explain Elizabeth Stuart prognostic score discrepancy metric", findings)
    assert "Stuart" in ans_stuart or "Prognostic" in ans_stuart or "Discrepancy" in ans_stuart

    ans_lill = narrator.answer_query("Explain Hubert Lilliefors composite normality goodness of fit test", findings)
    assert "Lilliefors" in ans_lill or "Normality" in ans_lill or "Goodness" in ans_lill

    ans_park = narrator.answer_query("Explain Richard Park log-linear residual variance heteroskedasticity test", findings)
    assert "Park" in ans_park or "Log-Linear" in ans_park or "Heteroskedasticity" in ans_park or "Variance" in ans_park

    ans_lfk = narrator.answer_query("Explain Luis Furuya-Kanamori and Suhail Doi LFK index of funnel plot asymmetry", findings)
    assert "LFK" in ans_lfk or "Funnel" in ans_lfk or "Doi" in ans_lfk

    ans_conover = narrator.answer_query("Explain W. J. Conover and Ronald Iman squared ranks scale dispersion test", findings)
    assert "Conover" in ans_conover or "Squared Ranks" in ans_conover or "Scale" in ans_conover or "Dispersion" in ans_conover

    ans_hb = narrator.answer_query("Explain Ben Hansen and Jake Bowers omnibus covariate balance test", findings)
    assert "Hansen" in ans_hb or "Bowers" in ans_hb or "Balance" in ans_hb or "Covariate" in ans_hb

    ans_caliper = narrator.answer_query("Explain Paul Rosenbaum propensity score caliper discordance metric", findings)
    assert "Rosenbaum" in ans_caliper or "Caliper" in ans_caliper or "Discordance" in ans_caliper or "Support" in ans_caliper

    ans_cvm = narrator.answer_query("Explain Harald Cramér and Richard von Mises empirical distribution function residual normality test", findings)
    assert "Cramér" in ans_cvm or "Cramer" in ans_cvm or "Mises" in ans_cvm or "Normality" in ans_cvm

    ans_cw = narrator.answer_query("Explain Cook-Weisberg fitted-value scale heteroskedasticity score test", findings)
    assert "Cook" in ans_cw or "Weisberg" in ans_cw or "Heteroskedasticity" in ans_cw or "Score" in ans_cw

    ans_pet = narrator.answer_query("Explain Stanley and Doucouliagos PET-PEESE meta-regression", findings)
    assert "PET" in ans_pet or "PEESE" in ans_pet or "Stanley" in ans_pet

    ans_sukh = narrator.answer_query("Explain B. V. Sukhatme rank-order scale dispersion test", findings)
    assert "Sukhatme" in ans_sukh or "Scale" in ans_sukh or "Dispersion" in ans_sukh

    ans_gps = narrator.answer_query("Explain Kosuke Imai and David van Dyk generalized propensity score balance", findings)
    assert "Imai" in ans_gps or "GPS" in ans_gps or "Propensity" in ans_gps or "Balance" in ans_gps

    ans_aks = narrator.answer_query("Explain Peter Austin Kolmogorov-Smirnov distributional balance test", findings)
    assert "Austin" in ans_aks or "KS" in ans_aks or "Kolmogorov" in ans_aks or "Distributional" in ans_aks

    ans_kuiper = narrator.answer_query("Explain Nicolaas Kuiper invariant empirical distribution function residual normality test", findings)
    assert "Kuiper" in ans_kuiper or "Normality" in ans_kuiper or "EDF" in ans_kuiper

    ans_covr = narrator.answer_query("Explain David Belsley COVRATIO covariance influence diagnostic", findings)
    assert "COVRATIO" in ans_covr or "Belsley" in ans_covr or "Influence" in ans_covr or "Determinant" in ans_covr

    ans_tang = narrator.answer_query("Explain Tang and Liu linear regression funnel asymmetry test", findings)
    assert "Tang" in ans_tang or "Liu" in ans_tang or "Funnel" in ans_tang or "Precision" in ans_tang

    ans_capon = narrator.answer_query("Explain Jack Capon expected normal order statistics scale dispersion test", findings)
    assert "Capon" in ans_capon or "Scale" in ans_capon or "Dispersion" in ans_capon or "Normal" in ans_capon

    ans_l1 = narrator.answer_query("Explain Stefano Iacus Gary King and Giuseppe Porro L1 multivariate imbalance metric", findings)
    assert "Iacus" in ans_l1 or "King" in ans_l1 or "L1" in ans_l1 or "Imbalance" in ans_l1

    ans_rubin_par = narrator.answer_query("Explain Donald Rubin regression surface non-parallelism test", findings)
    assert "Rubin" in ans_rubin_par or "Parallelism" in ans_rubin_par or "Surface" in ans_rubin_par or "Interaction" in ans_rubin_par

    ans_hosk = narrator.answer_query("Explain J. R. M. Hosking L-moments ratio residual normality test", findings)
    assert "Hosking" in ans_hosk or "L-Moments" in ans_hosk or "Normality" in ans_hosk

    ans_atk = narrator.answer_query("Explain Anthony Atkinson modified leverage-weighted influence metric", findings)
    assert "Atkinson" in ans_atk or "Influence" in ans_atk or "Leverage" in ans_atk or "Residual" in ans_atk

    ans_pust = narrator.answer_query("Explain Pustejovsky and Rodgers variance-stabilized funnel asymmetry test", findings)
    assert "Pustejovsky" in ans_pust or "Rodgers" in ans_pust or "Funnel" in ans_pust or "Variance" in ans_pust

    ans_moses = narrator.answer_query("Explain Lincoln Moses non-parametric sub-sample rank dispersion test", findings)
    assert "Moses" in ans_moses or "Scale" in ans_moses or "Dispersion" in ans_moses or "Sub-Sample" in ans_moses

    ans_eqq = narrator.answer_query("Explain Ho Imai King Stuart empirical qq quantile balance metric", findings)
    assert "eQQ" in ans_eqq or "Quantile" in ans_eqq or "Balance" in ans_eqq or "Stuart" in ans_eqq

    ans_lin = narrator.answer_query("Explain Winston Lin treatment-covariate centered interaction test", findings)
    assert "Lin" in ans_lin or "Interaction" in ans_lin or "Treatment" in ans_lin or "Heterogeneity" in ans_lin

    ans_sw = narrator.answer_query("Explain Samuel Shapiro and Martin Wilk omnibus residual normality test", findings)
    assert "Shapiro" in ans_sw or "Wilk" in ans_sw or "Normality" in ans_sw or "W" in ans_sw

    ans_hadi = narrator.answer_query("Explain Ali Hadi measure of overall potential influence in regression", findings)
    assert "Hadi" in ans_hadi or "Potential" in ans_hadi or "Influence" in ans_hadi or "Residual" in ans_hadi

    ans_schw = narrator.answer_query("Explain Guido Schwarzer arcsine transformed funnel asymmetry test", findings)
    assert "Schwarzer" in ans_schw or "Arcsine" in ans_schw or "Funnel" in ans_schw or "Asymmetry" in ans_schw

    ans_west = narrator.answer_query("Explain J. Westenberg interquartile range dispersion test", findings)
    assert "Westenberg" in ans_west or "Interquartile" in ans_west or "Scale" in ans_west or "Dispersion" in ans_west

    ans_rr = narrator.answer_query("Explain Paul Rosenbaum and Donald Rubin residual variance ratio balance test", findings)
    assert "Rosenbaum" in ans_rr or "Rubin" in ans_rr or "Residual" in ans_rr or "Variance" in ans_rr

    ans_iw = narrator.answer_query("Explain Guido Imbens and Jeffrey Wooldridge normalized quadratic difference metric", findings)
    assert "Imbens" in ans_iw or "Wooldridge" in ans_iw or "Quadratic" in ans_iw or "Balance" in ans_iw

    ans_dh = narrator.answer_query("Explain Doornik and Hansen omnibus residual normality test", findings)
    assert "Doornik" in ans_dh or "Hansen" in ans_dh or "Normality" in ans_dh or "DH" in ans_dh

    ans_welsch = narrator.answer_query("Explain Roy Welsch distance influence metric in regression", findings)
    assert "Welsch" in ans_welsch or "Distance" in ans_welsch or "Influence" in ans_welsch or "Residual" in ans_welsch

    ans_tes = narrator.answer_query("Explain John Ioannidis and Thomas Trikalinos test for excess significance", findings)
    assert "Ioannidis" in ans_tes or "Significance" in ans_tes or "TES" in ans_tes or "Excess" in ans_tes

    ans_obrien = narrator.answer_query("Explain Peter O'Brien homogeneity of variance test", findings)
    assert "O'Brien" in ans_obrien or "Variance" in ans_obrien or "Homogeneity" in ans_obrien or "Scale" in ans_obrien

    ans_hl = narrator.answer_query("Explain Paul Rosenbaum Hodges-Lehmann aligned rank covariate shift", findings)
    assert "Hodges-Lehmann" in ans_hl or "Shift" in ans_hl or "Rank" in ans_hl or "Rosenbaum" in ans_hl

    ans_rir = narrator.answer_query("Explain Kenneth Frank robustness of inference to replacement", findings)
    assert "Frank" in ans_rir or "Replacement" in ans_rir or "RIR" in ans_rir or "Inference" in ans_rir

    ans_rjb = narrator.answer_query("Explain Gel and Gastwirth robust Jarque-Bera normality test", findings)
    assert "Gel" in ans_rjb or "Gastwirth" in ans_rjb or "RJB" in ans_rjb or "Jarque-Bera" in ans_rjb

    ans_pena = narrator.answer_query("Explain Daniel Peña measure of influence in regression", findings)
    assert "Peña" in ans_pena or "Pena" in ans_pena or "Influence" in ans_pena or "Projection" in ans_pena

    ans_copas = narrator.answer_query("Explain John Copas and Frank Shi heuristic selection model funnel asymmetry test", findings)
    assert "Copas" in ans_copas or "Selection" in ans_copas or "Precision" in ans_copas or "Funnel" in ans_copas

    ans_cochran = narrator.answer_query("Explain William Cochran C outlier variance homogeneity test", findings)
    assert "Cochran" in ans_cochran or "Variance" in ans_cochran or "Outlier" in ans_cochran or "Scale" in ans_cochran

    ans_imbens = narrator.answer_query("Explain Guido Imbens parametric sensitivity contour boundary test", findings)
    assert "Imbens" in ans_imbens or "Sensitivity" in ans_imbens or "Contour" in ans_imbens or "Boundary" in ans_imbens

    ans_as = narrator.answer_query("Explain Peter Austin and Elizabeth Stuart inverse probability weighted standardized difference", findings)
    assert "Austin" in ans_as or "Stuart" in ans_as or "IPTW" in ans_as or "MASD" in ans_as or "Balance" in ans_as

    ans_szroeter = narrator.answer_query("Explain Jerzy Szroeter monotonic rank homoskedasticity test", findings)
    assert "Szroeter" in ans_szroeter or "Homoskedasticity" in ans_szroeter or "Rank" in ans_szroeter or "Monotonic" in ans_szroeter

    ans_ap = narrator.answer_query("Explain David Andrews and Daryl Pregibon data ellipsoid volume influence diagnostic", findings)
    assert "Andrews" in ans_ap or "Pregibon" in ans_ap or "Ellipsoid" in ans_ap or "Influence" in ans_ap

    ans_gs = narrator.answer_query("Explain Mitchell Gail and Richard Simon test for qualitative interactions", findings)
    assert "Gail" in ans_gs or "Simon" in ans_gs or "Qualitative" in ans_gs or "Reversal" in ans_gs

    ans_hartley = narrator.answer_query("Explain H. O. Hartley F_max maximum variance ratio test", findings)
    assert "Hartley" in ans_hartley or "F_max" in ans_hartley or "Variance" in ans_hartley or "Scale" in ans_hartley

    ans_kallus = narrator.answer_query("Explain Nathan Kallus minimax confounding bias bounds", findings)
    assert "Kallus" in ans_kallus or "Minimax" in ans_kallus or "Confounding" in ans_kallus or "Bias" in ans_kallus

    ans_cbps = narrator.answer_query("Explain Kosuke Imai and Marc Ratkovic CBPS overidentifying moment balance test", findings)
    assert "CBPS" in ans_cbps or "Imai" in ans_cbps or "Ratkovic" in ans_cbps or "Moment" in ans_cbps

    ans_ag = narrator.answer_query("Explain F. J. Anscombe and William Glynn normalizing kurtosis transformation", findings)
    assert "Anscombe" in ans_ag or "Glynn" in ans_ag or "Kurtosis" in ans_ag or "Transformation" in ans_ag

    ans_qn = narrator.answer_query("Explain Peter Rousseeuw and Christophe Croux Qn robust scale estimator", findings)
    assert "Rousseeuw" in ans_qn or "Croux" in ans_qn or "Qn" in ans_qn or "Scale" in ans_qn

    ans_pbg = narrator.answer_query("Explain Piantadosi Byar and Green likelihood ratio qualitative interaction test", findings)
    assert "Piantadosi" in ans_pbg or "Byar" in ans_pbg or "Qualitative" in ans_pbg or "Interaction" in ans_pbg

    ans_layard = narrator.answer_query("Explain Layard kurtosis robust variance homogeneity test", findings)
    assert "Layard" in ans_layard or "Kurtosis" in ans_layard or "Variance" in ans_layard or "Homogeneity" in ans_layard

    ans_silber = narrator.answer_query("Explain Paul Rosenbaum and Jeffrey Silber amplification of sensitivity to hidden bias", findings)
    assert "Rosenbaum" in ans_silber or "Silber" in ans_silber or "Amplification" in ans_silber or "Bias" in ans_silber

    ans_fogarty = narrator.answer_query("Explain Colin Fogarty studentized sensitivity bounds", findings)
    assert "Fogarty" in ans_fogarty or "Studentized" in ans_fogarty or "Sensitivity" in ans_fogarty or "Bounds" in ans_fogarty

    ans_ep = narrator.answer_query("Explain Epps and Pulley empirical characteristic function normality test", findings)
    assert "Epps" in ans_ep or "Pulley" in ans_ep or "Characteristic" in ans_ep or "Fourier" in ans_ep

    ans_ch = narrator.answer_query("Explain Samprit Chatterjee and Ali Hadi unified influence measure", findings)
    assert "Chatterjee" in ans_ch or "Hadi" in ans_ch or "Influence" in ans_ch or "Measure" in ans_ch

    ans_pan = narrator.answer_query("Explain Guohua Pan directional qualitative interaction score test", findings)
    assert "Pan" in ans_pan or "Qualitative" in ans_pan or "Score" in ans_pan or "Directional" in ans_pan

    ans_sam = narrator.answer_query("Explain Samiuddin and Atiqullah kurtosis adjusted scale homogeneity test", findings)
    assert "Samiuddin" in ans_sam or "Atiqullah" in ans_sam or "Kurtosis" in ans_sam or "Scale" in ans_sam

    ans_attr = narrator.answer_query("Explain Paul Rosenbaum attributable effect sensitivity analysis", findings)
    assert "Rosenbaum" in ans_attr or "Attributable" in ans_attr or "Sensitivity" in ans_attr or "Bias" in ans_attr

    ans_sbw = narrator.answer_query("Explain Jose Zubizarreta stable balancing weights diagnostic", findings)
    assert "Zubizarreta" in ans_sbw or "Stable" in ans_sbw or "Weights" in ans_sbw or "Balancing" in ans_sbw

    ans_bhz = narrator.answer_query("Explain Baringhaus Henze and Zirkler empirical characteristic function normality test", findings)
    assert "Baringhaus" in ans_bhz or "Henze" in ans_bhz or "Zirkler" in ans_bhz or "Characteristic" in ans_bhz or "Fourier" in ans_bhz

    ans_gl = narrator.answer_query("Explain Brian Gray and Robert Ling leverage residual joint influence metric", findings)
    assert "Gray" in ans_gl or "Ling" in ans_gl or "Leverage" in ans_gl or "Influence" in ans_gl

    ans_silva = narrator.answer_query("Explain Silvapulle and Sen likelihood ratio inversion test for qualitative interaction", findings)
    assert "Silvapulle" in ans_silva or "Sen" in ans_silva or "Qualitative" in ans_silva or "Inversion" in ans_silva

    ans_miller = narrator.answer_query("Explain Rupert Miller jackknife variance homogeneity test", findings)
    assert "Miller" in ans_miller or "Jackknife" in ans_miller or "Variance" in ans_miller or "Scale" in ans_miller

    ans_design = narrator.answer_query("Explain Paul Rosenbaum design sensitivity bound Gamma tilde", findings)
    assert "Rosenbaum" in ans_design or "Design" in ans_design or "Sensitivity" in ans_design or "Gamma" in ans_design

    ans_hhh = narrator.answer_query("Explain Hosman Hansen Holland causal sensitivity relation via partial correlation", findings)
    assert "Hosman" in ans_hhh or "Hansen" in ans_hhh or "Holland" in ans_hhh or "Sensitivity" in ans_hhh or "Partial" in ans_hhh

    ans_vas = narrator.answer_query("Explain Oldrich Vasicek sample entropy residual normality test", findings)
    assert "Vasicek" in ans_vas or "Entropy" in ans_vas or "Normality" in ans_vas or "Shannon" in ans_vas

    ans_rdz = narrator.answer_query("Explain Peter Rousseeuw and Bert van Zomeren robust distance diagnostic metric", findings)
    assert "Rousseeuw" in ans_rdz or "Zomeren" in ans_rdz or "Robust" in ans_rdz or "Distance" in ans_rdz or "Mahalanobis" in ans_rdz

    ans_berger = narrator.answer_query("Explain Roger Berger intersection-union test for qualitative interaction", findings)
    assert "Berger" in ans_berger or "Intersection" in ans_berger or "Union" in ans_berger or "Qualitative" in ans_berger

    ans_shoe = narrator.answer_query("Explain Terry Shoemaker kurtosis-adjusted variance homogeneity test", findings)
    assert "Shoemaker" in ans_shoe or "Kurtosis" in ans_shoe or "Variance" in ans_shoe or "Scale" in ans_shoe

    ans_ef = narrator.answer_query("Explain Paul Rosenbaum evidence factors sensitivity analysis bound Gamma EF", findings)
    assert "Rosenbaum" in ans_ef or "Evidence" in ans_ef or "Factors" in ans_ef or "Sensitivity" in ans_ef

    ans_hull = narrator.answer_query("Explain Ho Imai King Stuart convex hull support overlap metric", findings)
    assert "Ho" in ans_hull or "Imai" in ans_hull or "Convex" in ans_hull or "Hull" in ans_hull or "Overlap" in ans_hull

    ans_zk = narrator.answer_query("Explain Jin Zhang empirical likelihood goodness-of-fit normality test Z_K", findings)
    assert "Zhang" in ans_zk or "Empirical" in ans_zk or "Likelihood" in ans_zk or "Normality" in ans_zk

    ans_bacon = narrator.answer_query("Explain Billor Hadi Velleman BACON adaptive outlier and leverage diagnostic", findings)
    assert "BACON" in ans_bacon or "Billor" in ans_bacon or "Hadi" in ans_bacon or "Outlier" in ans_bacon

    ans_ds = narrator.answer_query("Explain David DeMets and Richard Simon qualitative interaction score test", findings)
    assert "DeMets" in ans_ds or "Simon" in ans_ds or "Qualitative" in ans_ds or "Interaction" in ans_ds

    ans_ba = narrator.answer_query("Explain George Box and Andersen kurtosis corrected variance test", findings)
    assert "Box" in ans_ba or "Andersen" in ans_ba or "Kurtosis" in ans_ba or "Variance" in ans_ba

    ans_diff = narrator.answer_query("Explain Paul Rosenbaum second-order differential comparison sensitivity bound", findings)
    assert "Differential" in ans_diff or "Rosenbaum" in ans_diff or "Sensitivity" in ans_diff or "Comparison" in ans_diff

    ans_bgh = narrator.answer_query("Explain Bitler Gelbach Hoynes quantile treatment disparity bound", findings)
    assert "Bitler" in ans_bgh or "Gelbach" in ans_bgh or "Hoynes" in ans_bgh or "Quantile" in ans_bgh or "Disparity" in ans_bgh

    ans_lm = narrator.answer_query("Explain Chien-Pai Lin and Govind Mudholkar jackknife mean-variance normality test", findings)
    assert "Lin" in ans_lm or "Mudholkar" in ans_lm or "Mean-Variance" in ans_lm or "Normality" in ans_lm or "Geary" in ans_lm

    ans_hw = narrator.answer_query("Explain David Hoaglin and Roy Welsch hat-matrix leverage ratio diagnostic", findings)
    assert "Hoaglin" in ans_hw or "Welsch" in ans_hw or "Leverage" in ans_hw or "Hat" in ans_hw or "Ratio" in ans_hw

    ans_phl = narrator.answer_query("Explain Stuart Pocock and Michael Hughes qualitative interaction contrast test", findings)
    assert "Pocock" in ans_phl or "Hughes" in ans_phl or "Qualitative" in ans_phl or "Interaction" in ans_phl or "Contrast" in ans_phl

    ans_ow = narrator.answer_query("Explain Overall Woodward modified variance homogeneity test", findings)
    assert "Overall" in ans_ow or "Woodward" in ans_ow or "Variance" in ans_ow or "Homogeneity" in ans_ow or "Scale" in ans_ow

    ans_dual = narrator.answer_query("Explain Paul Rosenbaum dual control observational sensitivity bound", findings)
    assert "Rosenbaum" in ans_dual or "Dual" in ans_dual or "Control" in ans_dual or "Sensitivity" in ans_dual or "Bound" in ans_dual

    ans_eb = narrator.answer_query("Explain Jens Hainmueller entropy balancing treatment discrepancy", findings)
    assert "Hainmueller" in ans_eb or "Entropy" in ans_eb or "Balancing" in ans_eb or "Discrepancy" in ans_eb

    ans_bm = narrator.answer_query("Explain Christian Bontemps and Nour Meddahi Hermite polynomial moment normality test", findings)
    assert "Bontemps" in ans_bm or "Meddahi" in ans_bm or "Hermite" in ans_bm or "Normality" in ans_bm or "Moment" in ans_bm

    ans_yohai = narrator.answer_query("Explain Victor Yohai high-breakdown MM-estimator robust slope discrepancy", findings)
    assert "Yohai" in ans_yohai or "MM" in ans_yohai or "Estimator" in ans_yohai or "Robust" in ans_yohai or "Discrepancy" in ans_yohai

    ans_cr = narrator.answer_query("Explain Ciprian Crainiceanu and David Ruppert restricted likelihood ratio test", findings)
    assert "Crainiceanu" in ans_cr or "Ruppert" in ans_cr or "RLRT" in ans_cr or "Restricted" in ans_cr

    ans_ll = narrator.answer_query("Explain Wei-Yin Lim and Wei-Liem Loh ratio-of-variances robust homogeneity test", findings)
    assert "Lim" in ans_ll or "Loh" in ans_ll or "Variance" in ans_ll or "Homogeneity" in ans_ll

    ans_cm = narrator.answer_query("Explain Paul Rosenbaum cross-match sensitivity analysis", findings)
    assert "Rosenbaum" in ans_cm or "Cross" in ans_cm or "Match" in ans_cm or "Sensitivity" in ans_cm

    ans_ai = narrator.answer_query("Explain Susan Athey and Guido Imbens recursive partitioning causal disparity bound", findings)
    assert "Athey" in ans_ai or "Imbens" in ans_ai or "Partitioning" in ans_ai or "Disparity" in ans_ai

    ans_sp = narrator.answer_query("Explain David Spiegelhalter omnibus residual normality test", findings)
    assert "Spiegelhalter" in ans_sp or "Normality" in ans_sp or "Order" in ans_sp or "Omnibus" in ans_sp

    ans_ham = narrator.answer_query("Explain Frank Hampel three-part redescending M-estimator robust slope discrepancy", findings)
    assert "Hampel" in ans_ham or "Redescending" in ans_ham or "Estimator" in ans_ham or "Robust" in ans_ham

    ans_cr = narrator.answer_query("Explain Ciprian Crainiceanu and David Ruppert restricted likelihood ratio test", findings)
    assert "Crainiceanu" in ans_cr or "Ruppert" in ans_cr or "RLRT" in ans_cr or "Likelihood" in ans_cr or "Ratio" in ans_cr

    ans_ll = narrator.answer_query("Explain Wei-Yin Lim and Wei-Liem Loh ratio-of-variances robust test", findings)
    assert "Lim" in ans_ll or "Loh" in ans_ll or "Ratio" in ans_ll or "Variance" in ans_ll or "Homogeneity" in ans_ll

    ans_cm = narrator.answer_query("Explain Paul Rosenbaum cross match sensitivity test", findings)
    assert "Rosenbaum" in ans_cm or "Cross" in ans_cm or "Match" in ans_cm or "Sensitivity" in ans_cm or "Bound" in ans_cm

    ans_ai = narrator.answer_query("Explain Susan Athey and Guido Imbens recursive partitioning causal disparity", findings)
    assert "Athey" in ans_ai or "Imbens" in ans_ai or "Causal" in ans_ai or "Disparity" in ans_ai or "Partitioning" in ans_ai

    ans_sp = narrator.answer_query("Explain David Spiegelhalter omnibus residual normality test", findings)
    assert "Spiegelhalter" in ans_sp or "Omnibus" in ans_sp or "Normality" in ans_sp or "Residual" in ans_sp or "Order" in ans_sp

    ans_ham = narrator.answer_query("Explain Frank Hampel three-part redescending M-estimator robust slope", findings)
    assert "Hampel" in ans_ham or "Redescending" in ans_ham or "Estimator" in ans_ham or "Robust" in ans_ham or "Slope" in ans_ham

    ans_vm = narrator.answer_query("Explain Geert Verbeke and Geert Molenberghs score test for random effect variance", findings)
    assert "Verbeke" in ans_vm or "Molenberghs" in ans_vm or "Random" in ans_vm or "Variance" in ans_vm

    ans_cj = narrator.answer_query("Explain Conover Johnson squared ranks test for scale dispersion", findings)
    assert "Conover" in ans_cj or "Johnson" in ans_cj or "Squared Ranks" in ans_cj or "Dispersion" in ans_cj

    ans_rh = narrator.answer_query("Explain Paul Rosenbaum dynamic Huber sensitivity bounds", findings)
    assert "Rosenbaum" in ans_rh or "Huber" in ans_rh or "Sensitivity" in ans_rh or "M-Statistic" in ans_rh

    ans_iks = narrator.answer_query("Explain Kosuke Imai and Gary King propensity balance disparity", findings)
    assert "Imai" in ans_iks or "King" in ans_iks or "Balance" in ans_iks or "Disparity" in ans_iks

    ans_msl = narrator.answer_query("Explain Mudholkar Srivastava Lin cube-root normality test", findings)
    assert "Mudholkar" in ans_msl or "Lin" in ans_msl or "Normality" in ans_msl or "Cube-Root" in ans_msl or "MSL" in ans_msl

    ans_and = narrator.answer_query("Explain David Andrews sine wave redescending M-estimator", findings)
    assert "Andrews" in ans_and or "Sine" in ans_and or "Wave" in ans_and or "Estimator" in ans_and

    ans_hir = narrator.answer_query("Explain Chihiro Hirotsu cumulative chi-squared statistic for ordered alternatives", findings)
    assert "Hirotsu" in ans_hir or "Cumulative" in ans_hir or "Chi" in ans_hir or "Ordered" in ans_hir

    ans_bk = narrator.answer_query("Explain Bartlett and Kendall log-variance transformation ANOVA homogeneity test", findings)
    assert "Bartlett" in ans_bk or "Kendall" in ans_bk or "Log-Variance" in ans_bk or "Variance" in ans_bk

    ans_adap = narrator.answer_query("Explain Paul Rosenbaum adaptive rank U-statistic sensitivity bounds", findings)
    assert "Rosenbaum" in ans_adap or "Adaptive" in ans_adap or "Rank" in ans_adap or "Sensitivity" in ans_adap

    ans_aim = narrator.answer_query("Explain Alberto Abadie and Guido Imbens bias-corrected matching disparity", findings)
    assert "Abadie" in ans_aim or "Imbens" in ans_aim or "Matching" in ans_aim or "Disparity" in ans_aim or "Bias" in ans_aim

    ans_mi = narrator.answer_query("Explain Jorge Martinez and Boris Iglewicz studentized jackknife scale normality test", findings)
    assert "Martinez" in ans_mi or "Iglewicz" in ans_mi or "Jackknife" in ans_mi or "Normality" in ans_mi or "Scale" in ans_mi

    ans_bis = narrator.answer_query("Explain Albert Beaton and John Tukey bisquare biweight redescending M-estimator", findings)
    assert "Beaton" in ans_bis or "Tukey" in ans_bis or "Bisquare" in ans_bis or "Biweight" in ans_bis or "Estimator" in ans_bis

    ans_ad = narrator.answer_query("Explain Pettitt Anderson-Darling multi-sample non-parametric heterogeneity test", findings)
    assert "Anderson" in ans_ad or "Pettitt" in ans_ad or "Heterogeneity" in ans_ad or "Distribution" in ans_ad

    ans_box = narrator.answer_query("Explain Box M variance homogeneity test", findings)
    assert "Box" in ans_box or "Variance" in ans_box or "Homogeneity" in ans_box or "Likelihood" in ans_box

    ans_cal = narrator.answer_query("Explain Paul Rosenbaum adaptive caliper-matched design sensitivity bound", findings)
    assert "Rosenbaum" in ans_cal or "Caliper" in ans_cal or "Sensitivity" in ans_cal or "Matched" in ans_cal

    ans_hajek = narrator.answer_query("Explain Hajek normalized inverse probability weighting IPW discrepancy", findings)
    assert "Hájek" in ans_hajek or "Hajek" in ans_hajek or "IPW" in ans_hajek or "Weighting" in ans_hajek or "Discrepancy" in ans_hajek

    ans_bs = narrator.answer_query("Explain Kenneth Bowman and Shenton omnibus normality test", findings)
    assert "Bowman" in ans_bs or "Shenton" in ans_bs or "Normality" in ans_bs or "Skewness" in ans_bs or "Kurtosis" in ans_bs

    ans_lad = narrator.answer_query("Explain Roger Koenker and Gilbert Bassett L1 median regression LAD estimator", findings)
    assert "Koenker" in ans_lad or "Bassett" in ans_lad or "LAD" in ans_lad or "Median" in ans_lad or "Estimator" in ans_lad

    ans_boh = narrator.answer_query("Explain Bohning profile likelihood score test", findings)
    assert "Böhning" in ans_boh or "Bohning" in ans_boh or "Profile" in ans_boh or "Heterogeneity" in ans_boh

    ans_ob = narrator.answer_query("Explain OBrien generalized transform scale test", findings)
    assert "O'Brien" in ans_ob or "OBrien" in ans_ob or "Transform" in ans_ob or "Scale" in ans_ob

    ans_ttm = narrator.answer_query("Explain Paul Rosenbaum two-tiered trimmed matching sensitivity bound", findings)
    assert "Rosenbaum" in ans_ttm or "Trimmed" in ans_ttm or "Matching" in ans_ttm or "Sensitivity" in ans_ttm

    ans_hir = narrator.answer_query("Explain Hirano Imbens Ridder spline IPW discrepancy", findings)
    assert "Hirano" in ans_hir or "Imbens" in ans_hir or "Ridder" in ans_hir or "Spline" in ans_hir or "IPW" in ans_hir

    ans_step = narrator.answer_query("Explain Stephenson polynomial rank residual normality test", findings)
    assert "Stephenson" in ans_step or "Rank" in ans_step or "Normality" in ans_step or "Polynomial" in ans_step

    ans_s = narrator.answer_query("Explain Peter Rousseeuw S-estimator robust regression slope discrepancy", findings)
    assert "Rousseeuw" in ans_s or "S-Estimator" in ans_s or "Breakdown" in ans_s or "Leverage" in ans_s

    ans_ss = narrator.answer_query("Explain Scholz-Stephens K-sample Anderson-Darling heterogeneity test", findings)
    assert "Scholz" in ans_ss or "Stephens" in ans_ss or "Anderson" in ans_ss or "Heterogeneity" in ans_ss

    ans_welch = narrator.answer_query("Explain Welch heteroscedastic multi-stratum ANOVA test", findings)
    assert "Welch" in ans_welch or "ANOVA" in ans_welch or "Heteroscedastic" in ans_welch

    ans_hl = narrator.answer_query("Explain Paul Rosenbaum Hodges-Lehmann point estimate sensitivity bounds", findings)
    assert "Rosenbaum" in ans_hl or "Hodges" in ans_hl or "Lehmann" in ans_hl or "Sensitivity" in ans_hl

    ans_msm = narrator.answer_query("Explain Hernan Robins stabilized marginal structural model MSM disparity", findings)
    assert "Hernán" in ans_msm or "Hernan" in ans_msm or "Robins" in ans_msm or "MSM" in ans_msm or "Marginal" in ans_msm

    ans_ppcc = narrator.answer_query("Explain Filliben PPCC probability plot correlation coefficient normality test", findings)
    assert "Filliben" in ans_ppcc or "PPCC" in ans_ppcc or "Probability" in ans_ppcc or "Normality" in ans_ppcc

    ans_lms = narrator.answer_query("Explain Peter Rousseeuw Least Median of Squares LMS 50 percent breakdown estimator", findings)
    assert "Rousseeuw" in ans_lms or "LMS" in ans_lms or "Median" in ans_lms or "Breakdown" in ans_lms


def test_end_to_end_pipeline(tmp_path):
    res = run_adversarial_pipeline(
        input_path=DATA_DIR / "berkeley_admissions.csv",
        target="admitted",
        out_dir=tmp_path / "test_out",
    )
    assert res["status"] == "complete"
    assert len(res["adversarial_findings"]) > 0
    assert (tmp_path / "test_out" / "adversarial_audit_report.html").exists()
    assert (tmp_path / "test_out" / "adversarial_audit_report.md").exists()
    assert (tmp_path / "test_out" / "findings.json").exists()


if __name__ == "__main__":
    import tempfile
    import shutil

    print("Running test_berkeley_admissions_falsification...")
    test_berkeley_admissions_falsification()
    print("Running test_simpsons_churn_falsification...")
    test_simpsons_churn_falsification()
    print("Running test_confounder_variance_loss_and_leakage...")
    test_confounder_variance_loss_and_leakage()
    print("Running test_vectorized_bootstrap_speed_and_stability...")
    test_vectorized_bootstrap_speed_and_stability()
    print("Running test_llm_narrator_risk_score_and_copilot...")
    test_llm_narrator_risk_score_and_copilot()
    print("Running test_end_to_end_pipeline...")
    local_temp = Path(__file__).resolve().parent.parent / ".pytest_temp" / "manual_run"
    local_temp.mkdir(parents=True, exist_ok=True)
    try:
        test_end_to_end_pipeline(local_temp)
    finally:
        shutil.rmtree(local_temp, ignore_errors=True)
    print("ALL 6 EXPANDED TESTS PASSED CLEANLY!")
