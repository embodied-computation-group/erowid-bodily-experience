# Mediation of the cardiac-difficulty link: cardiac share -> anxiety -> Difficult.
#
# Run from the repo root, after prep_data.py:
#   Rscript src/analysis/mediation/mediation.R                    # 1,000 draws -> results/mediation/
#   Rscript src/analysis/mediation/mediation.R --draws 50 --out <dir>   # quick timing run
#
# Data: data/processed/mediation/model_data.csv, one row per report tagged Difficult or
# Positive (mainline rule), class not Other or Excluded, with a masked rating.
#   cardiac   share of the report's topic-assigned sentences in the cardiac domain
#   anxiety   masked LLM rating 0-4 (interoceptive sentences removed before rating)
#   paranoia  masked LLM rating 0-4
#   difficult 1 = Difficult, 0 = Positive
# cardiac, anxiety and paranoia are z-scored once, on the full analysed sample; every
# model (including the subgroup models) uses these same units.
# Drug class enters as dummies, reference Psychedelic.
#
# Probit models: `difficult` declared ordered, DWLS point estimates (identical to WLSMV,
# which lavaan 0.7 does not accept together with se = "bootstrap"), delta
# parameterization (lavaan default): effects on Difficult are on the latent-response
# scale, whose variance conditional on the exogenous covariates is fixed to 1.
# Inference: nonparametric bootstrap, percentile 95% CIs, iseed 42, run on a fixed number
# of snow workers so the draws are reproducible.
#
# Models (one CSV each in the output folder):
#   1 primary      anxiety only, probit, class-adjusted, dCan labels Cannabinoid -> cardiac
#   2 paranoia     paranoia only, same spec
#   3 parallel     anxiety + paranoia, residual covariance (exploratory model A)
#   4 lpm          primary as a linear probability model (ML): probability units
#   5 cannabinoid  Cannabinoid reports only, no class terms
#   6 groups       Cannabinoid vs Stimulant multigroup, anxiety only, all paths free
#   7 direction    reverse model (anxiety -> cardiac -> Difficult) beside the forward
#                  (primary) model; both saturated, so fit cannot choose between them

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages({ library(lavaan); library(jsonlite) })

args <- commandArgs(trailingOnly = TRUE)
arg <- function(flag, default) { i <- match(flag, args); if (is.na(i)) default else args[i + 1] }
B     <- as.integer(arg("--draws", 1000))
out   <- arg("--out", "results/mediation")
SEED  <- 42L
NCPUS <- 8L   # fixed: the bootstrap draws depend on the worker count, not on the machine
dir.create(out, showWarnings = FALSE, recursive = TRUE)
t_start <- Sys.time()

# ---------------------------------------------------------------- data -----------
d <- read.csv("data/processed/mediation/model_data.csv", stringsAsFactors = FALSE)
stopifnot(!anyNA(d), all(d$difficult %in% 0:1), !"Other" %in% d$drug_class)
z <- function(x) as.numeric(scale(x))
d$cardiac  <- z(d$cardiac)
d$anxiety  <- z(d$anxiety)
d$paranoia <- z(d$paranoia)
classes <- setdiff(sort(unique(d$drug_class)), "Psychedelic")
for (k in classes) d[[k]] <- as.integer(d$drug_class == k)
cls    <- paste(classes, collapse = " + ")
others <- paste(setdiff(classes, "Cannabinoid"), collapse = " + ")
cat("n =", nrow(d), "| Difficult", sum(d$difficult), "| Positive", sum(1 - d$difficult),
    "| reference Psychedelic | draws", B, "\n\n")

# ---------------------------------------------------------------- syntax ---------
single <- function(m, with_class = TRUE) {
  x <- if (with_class) paste0(" + ", cls) else ""
  paste(c(
    if (with_class) paste0("cardiac ~ dCan*Cannabinoid + ", others),
    paste0(m, " ~ a*cardiac", x),
    paste0("difficult ~ c*cardiac + b*", m, x),
    "indirect := a*b",
    "total := c + a*b",
    "prop_mediated := a*b/(c + a*b)",
    if (with_class) c("can_via_cardiac := dCan*(c + a*b)",
                      paste0("can_via_cardiac_", m, " := dCan*a*b"))), collapse = "\n")
}

parallel_model <- paste(c(
  paste0("cardiac ~ dCan*Cannabinoid + ", others),
  paste0("anxiety  ~ a1*cardiac + ", cls),
  paste0("paranoia ~ a2*cardiac + ", cls),
  "anxiety ~~ paranoia",
  paste0("difficult ~ c*cardiac + b1*anxiety + b2*paranoia + ", cls),
  "ind_anx  := a1*b1",
  "ind_par  := a2*b2",
  "indirect := a1*b1 + a2*b2",
  "total    := c + a1*b1 + a2*b2",
  "prop_mediated := (a1*b1 + a2*b2)/(c + a1*b1 + a2*b2)",
  "can_via_cardiac := dCan*(c + a1*b1 + a2*b2)",
  "can_via_cardiac_mediators := dCan*(a1*b1 + a2*b2)"), collapse = "\n")

reverse_model <- paste(c(
  paste0("anxiety ~ ", cls),
  paste0("cardiac ~ a*anxiety + ", cls),
  paste0("difficult ~ c*anxiety + b*cardiac + ", cls),
  "indirect := a*b",
  "total := c + a*b",
  "prop_mediated := a*b/(c + a*b)"), collapse = "\n")

groups_free <- "
anxiety ~ c(a_can, a_sti)*cardiac
difficult ~ c(c_can, c_sti)*cardiac + c(b_can, b_sti)*anxiety
ind_can  := a_can*b_can
ind_sti  := a_sti*b_sti
tot_can  := c_can + a_can*b_can
tot_sti  := c_sti + a_sti*b_sti
prop_can := a_can*b_can/(c_can + a_can*b_can)
prop_sti := a_sti*b_sti/(c_sti + a_sti*b_sti)
diff_a    := a_can - a_sti
diff_b    := b_can - b_sti
diff_c    := c_can - c_sti
diff_ind  := a_can*b_can - a_sti*b_sti
diff_tot  := (c_can + a_can*b_can) - (c_sti + a_sti*b_sti)
diff_prop := a_can*b_can/(c_can + a_can*b_can) - a_sti*b_sti/(c_sti + a_sti*b_sti)
"
groups_equal <- "
anxiety ~ c(a, a)*cardiac
difficult ~ c(cc, cc)*cardiac + c(b, b)*anxiety
"

# ---------------------------------------------------------------- helpers --------
timings <- list()
boot_fit <- function(name, model, data, probit = TRUE, ...) {
  t0 <- Sys.time()
  fit <- sem(model, data = data, ordered = if (probit) "difficult" else NULL,
             estimator = if (probit) "DWLS" else "ML",
             se = "bootstrap", bootstrap = B, iseed = SEED, parallel = "snow", ncpus = NCPUS, ...)
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  timings[[name]] <<- round(secs, 1)
  cat(sprintf("[%s] %d draws in %.1f s\n", name, B, secs))
  fit
}
n_boot_ok <- function(fit) nrow(lavInspect(fit, "boot"))

tidy <- function(fit, model, ci_type = "bootstrap_percentile") {
  pe <- parameterEstimates(fit, ci = TRUE, level = 0.95,
                           boot.ci.type = if (ci_type == "bootstrap_percentile") "perc" else "norm")
  pe <- pe[pe$op %in% c("~", ":=") | (pe$op == "~~" & pe$lhs != pe$rhs), ]
  pe$label <- ifelse(pe$label == "", paste0(pe$lhs, pe$op, pe$rhs), pe$label)
  grp <- if ("group" %in% names(pe)) pe$group else 1L
  labs <- lavInspect(fit, "group.label")
  pe$group <- if (length(labs) > 1) ifelse(grp == 0, "", labs[pmax(grp, 1)]) else ""
  pe <- pe[!duplicated(pe[, c("label", "group")]), ]
  data.frame(label = pe$label, est = pe$est, se = pe$se, ci.lower = pe$ci.lower,
             ci.upper = pe$ci.upper, pvalue = pe$pvalue, ci_type = ci_type, model = model,
             n = lavInspect(fit, "ntotal"), lhs = pe$lhs, op = pe$op, rhs = pe$rhs,
             group = pe$group,
             n_boot = if (ci_type == "bootstrap_percentile") n_boot_ok(fit) else NA_integer_,
             stringsAsFactors = FALSE)
}
q <- function(tab, lab) {        # one quantity as a JSON-ready list
  r <- tab[tab$label == lab, ][1, ]
  list(est = r$est, se = r$se, ci_lower = r$ci.lower, ci_upper = r$ci.upper,
       pvalue = r$pvalue, ci_type = r$ci_type)
}
qs <- function(tab, labs) setNames(lapply(labs, function(l) q(tab, l)), labs)
save_csv <- function(tab, file) write.csv(tab, file.path(out, file), row.names = FALSE)
show <- function(tab, labs) {
  print(tab[tab$label %in% labs, c("label", "group", "est", "se", "ci.lower", "ci.upper")],
        row.names = FALSE, digits = 3); cat("\n")
}
same_point <- function(f_boot, f_wlsmv) {   # DWLS bootstrap fit must equal WLSMV estimates
  dlt <- max(abs(coef(f_boot) - coef(f_wlsmv)))
  stopifnot(dlt < 1e-6)
  invisible(dlt)
}
core <- c("dCan", "a", "b", "c", "indirect", "total", "prop_mediated",
          "can_via_cardiac", "can_via_cardiac_anxiety")

# ---------------------------------------------------------------- 1 primary ------
m1 <- single("anxiety")
f1_w <- sem(m1, data = d, ordered = "difficult", estimator = "WLSMV")
f1   <- boot_fit("1_primary", m1, d)
same_point(f1, f1_w)
t1 <- tidy(f1, "1_primary_anxiety_probit")
cat("== 1 primary: anxiety, probit, class-adjusted ==\n"); show(t1, core)
save_csv(t1, "model1_primary_anxiety_probit.csv")
sink(file.path(out, "model_primary_summary.txt"))
cat("Primary mediation model: cardiac share -> anxiety (masked) -> Difficult vs Positive\n",
    "Point estimates and fit: WLSMV (robust delta-method SEs below).\n",
    "Bootstrap percentile 95% CIs (", n_boot_ok(f1), " successful of ", B,
    " draws, DWLS, iseed ", SEED, ") are listed at the end.\n\n", sep = "")
print(summary(f1_w, rsquare = TRUE))
cat("\n\nBootstrap percentile 95% CIs, labelled parameters:\n")
print(t1[t1$label %in% core, c("label", "est", "se", "ci.lower", "ci.upper", "pvalue")],
      row.names = FALSE, digits = 4)
sink()

# ---------------------------------------------------------------- 2 paranoia -----
m2 <- single("paranoia")
f2 <- boot_fit("2_paranoia", m2, d)
t2 <- tidy(f2, "2_paranoia_probit")
cat("== 2 paranoia only ==\n"); show(t2, c(core, "can_via_cardiac_paranoia"))
save_csv(t2, "model2_paranoia_probit.csv")

# ---------------------------------------------------------------- 3 parallel -----
f3_w <- sem(parallel_model, data = d, ordered = "difficult", estimator = "WLSMV")
f3   <- boot_fit("3_parallel", parallel_model, d)
same_point(f3, f3_w)
t3 <- tidy(f3, "3_parallel_anxiety_paranoia_probit")
lab3 <- c("dCan", "a1", "a2", "b1", "b2", "c", "ind_anx", "ind_par", "indirect", "total",
          "prop_mediated", "can_via_cardiac", "can_via_cardiac_mediators")
cat("== 3 parallel anxiety + paranoia (exploratory model A spec) ==\n"); show(t3, lab3)
save_csv(t3, "model3_parallel_probit.csv")

# ---------------------------------------------------------------- 4 lpm ----------
f4 <- boot_fit("4_lpm", m1, d, probit = FALSE)
t4 <- tidy(f4, "4_linear_probability_ml")
cat("== 4 linear probability (probability units) ==\n"); show(t4, core)
save_csv(t4, "model4_linear_probability.csv")

# ---------------------------------------------------------------- 5 cannabinoid --
dc <- d[d$drug_class == "Cannabinoid", ]
f5 <- boot_fit("5_cannabinoid", single("anxiety", with_class = FALSE), dc)
t5 <- tidy(f5, "5_cannabinoid_only_probit")
cat("== 5 Cannabinoid reports only (n =", nrow(dc), ") ==\n"); show(t5, core)
save_csv(t5, "model5_cannabinoid_only.csv")

# ---------------------------------------------------------------- 6 groups -------
dg <- d[d$drug_class %in% c("Cannabinoid", "Stimulant"), ]
glabs <- c("Cannabinoid", "Stimulant")   # fixes group order (see exploratory groups.R)
f6 <- boot_fit("6_groups", groups_free, dg, group = "drug_class", group.label = glabs)
stopifnot(identical(lavInspect(f6, "group.label"), glabs))
t6 <- tidy(f6, "6_groups_cannabinoid_vs_stimulant")
f6_free <- sem(groups_free, data = dg, ordered = "difficult", estimator = "WLSMV",
               group = "drug_class", group.label = glabs)
f6_eq   <- sem(groups_equal, data = dg, ordered = "difficult", estimator = "WLSMV",
               group = "drug_class", group.label = glabs)
same_point(f6, f6_free)
lrt <- lavTestLRT(f6_eq, f6_free)
omni <- list(chisq_diff = lrt[2, "Chisq diff"], df_diff = lrt[2, "Df diff"],
             pvalue = lrt[2, "Pr(>Chisq)"], method = attr(lrt, "heading"))
lab6 <- c("a_can", "a_sti", "b_can", "b_sti", "c_can", "c_sti", "ind_can", "ind_sti",
          "tot_can", "tot_sti", "prop_can", "prop_sti", "diff_a", "diff_b", "diff_c",
          "diff_ind", "diff_tot", "diff_prop")
grp_desc <- lapply(split(dg, dg$drug_class), function(x)
  list(n = nrow(x), n_difficult = sum(x$difficult), p_difficult = mean(x$difficult),
       mean_cardiac_z = mean(x$cardiac), mean_anxiety_z = mean(x$anxiety)))
cat("== 6 Cannabinoid vs Stimulant, anxiety only, paths free ==\n"); show(t6, lab6)
cat("omnibus a, b, c equal across groups: chisq diff", round(omni$chisq_diff, 2), "df",
    omni$df_diff, "p", signif(omni$pvalue, 3), "\n\n")
save_csv(t6, "model6_groups_cannabinoid_vs_stimulant.csv")
save_csv(data.frame(test = "a, b, c equal across groups (scaled difference, WLSMV)",
                    chisq_diff = omni$chisq_diff, df_diff = omni$df_diff, pvalue = omni$pvalue,
                    n = nrow(dg)), "model6_groups_equal_paths_test.csv")

# ---------------------------------------------------------------- 7 direction ----
f7_w <- sem(reverse_model, data = d, ordered = "difficult", estimator = "WLSMV")
f7   <- boot_fit("7_reverse", reverse_model, d)
same_point(f7, f7_w)
t7 <- rbind(transform(t1, model = "7_forward_cardiac_anxiety_difficult (= model 1)"),
            tidy(f7, "7_reverse_anxiety_cardiac_difficult"))
df_fwd <- fitMeasures(f1_w, "df"); df_rev <- fitMeasures(f7_w, "df")
cat("== 7 forward vs reverse (df", df_fwd, "and", df_rev, ") ==\n")
print(t7[t7$label %in% c("a", "b", "c", "indirect", "total", "prop_mediated"),
         c("model", "label", "est", "ci.lower", "ci.upper")], row.names = FALSE, digits = 3)
save_csv(t7, "model7_direction_forward_vs_reverse.csv")

# ---------------------------------------------------------------- summary.json ---
runtime <- round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 1)
summ <- list(
  spec = "Mediation of the cardiac-difficulty link",
  data = "data/processed/mediation/model_data.csv",
  scale_note = paste("cardiac, anxiety, paranoia z-scored on the analysed sample;",
                     "probit effects on the latent-response scale (delta parameterization);",
                     "model 4 in probability units"),
  inference = list(bootstrap_draws = B, seed = SEED, snow_workers = NCPUS,
                   ci = "nonparametric bootstrap, percentile 95%",
                   probit_estimator = "DWLS point estimates (= WLSMV), bootstrap SEs/CIs"),
  versions = list(R = R.version.string, lavaan = as.character(packageVersion("lavaan"))),
  runtime_minutes = runtime, runtime_seconds_per_model = timings,
  primary = c(list(
    model = "cardiac -> anxiety -> Difficult, probit, class-adjusted (reference Psychedelic)",
    n = nrow(d), n_difficult = sum(d$difficult), n_positive = sum(1 - d$difficult),
    n_per_class = as.list(table(d$drug_class)), n_boot_ok = n_boot_ok(f1),
    df = unname(df_fwd)), qs(t1, core)),
  checks = list(
    paranoia_only = c(list(n_boot_ok = n_boot_ok(f2)),
                      qs(t2, c("a", "b", "c", "indirect", "total", "prop_mediated"))),
    parallel_anxiety_paranoia = c(list(n_boot_ok = n_boot_ok(f3)), qs(t3, lab3)),
    linear_probability = c(list(units = "probability", n_boot_ok = n_boot_ok(f4)), qs(t4, core)),
    cannabinoid_only = c(list(n = nrow(dc), n_boot_ok = n_boot_ok(f5)),
                         qs(t5, c("a", "b", "c", "indirect", "total", "prop_mediated"))),
    cannabinoid_vs_stimulant = c(list(n = nrow(dg), n_boot_ok = n_boot_ok(f6),
                                      groups = grp_desc, equal_paths_test = omni),
                                 qs(t6, lab6)),
    reverse_direction = c(list(df_forward = unname(df_fwd), df_reverse = unname(df_rev),
                               n_boot_ok = n_boot_ok(f7),
                               note = "both models saturated; fit cannot choose the direction"),
                          qs(t7[t7$model == "7_reverse_anxiety_cardiac_difficult", ],
                             c("a", "b", "c", "indirect", "total", "prop_mediated")))))
write_json(summ, file.path(out, "summary.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
cat("total runtime", runtime, "min; written to", out, "\n")
