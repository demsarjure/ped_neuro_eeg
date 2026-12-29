# Second analysis: epochs near blinks (analysis_spec.md, Eyes-open epochs) --------------
# The rule was written before these results were computed. 5 s is the analysis, 15 s
# the check. Children excluded here leave both groups before matching.

# libraries and utils ----------------------------------------------------------
library(tidyverse)

source("./utils/fits.R")

model1 <- compile_model("diff_t")
model2 <- compile_model("group_age_t")

group_results <- list()
age_results <- list()
for (window in c(5, 15)) {
  label <- paste0("eyes open (", window, " s)")
  df <- load_metrics(paste0("eyes_open_", window, "s"))

  for (metric in c("lh_rh", "intra", "mean_conn", "alpha_adj_db", "lh_rh_nofront")) {
    group_results[[length(group_results) + 1]] <- fit_model1(model1, df, metric, label, "alpha")$summary
  }
  group_results[[length(group_results) + 1]] <- fit_model1(
    model1, df, "lh_rh", paste0(label, ", adjusted for alpha power"), "alpha",
    covariates = "alpha_adj_db"
  )$summary
  age_results[[length(age_results) + 1]] <- fit_model2(model2, df, "lh_rh", label, "alpha")$summary
}

# save -----------------------------------------------------------------------------
write_csv(bind_rows(group_results), "./results/eyes_open.csv")
write_csv(bind_rows(age_results), "./results/eyes_open_age.csv")

print(bind_rows(group_results) %>% select(analysis, metric, n_test, n_control, mu, mu_lower, mu_upper, p_below, problems), n = Inf)
print(bind_rows(age_results) %>% select(analysis, parameter, mean, lower, upper, p_below, problems), n = Inf)
