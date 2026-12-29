# Connectivity with other references (analysis_spec.md, Other references) ---------------
# Model 1 for each reference and epoch set. The common average is fitted as well, so
# that all rows of the table come from the same script.

# libraries and utils ----------------------------------------------------------
library(tidyverse)

source("./utils/fits.R")

model1 <- compile_model("diff_t")
metrics <- load_metrics("references")

results <- list()
for (set in unique(metrics$epochs)) {
  for (ref in unique(metrics$reference)) {
    df <- metrics %>% filter(epochs == set, reference == ref)
    label <- paste0(set, ", ", ref)

    for (metric in c("lh_rh", "intra", "mean_conn", "alpha_adj_db")) {
      results[[length(results) + 1]] <- fit_model1(model1, df, metric, label, "alpha")$summary
    }
    results[[length(results) + 1]] <- fit_model1(
      model1, df, "lh_rh", paste0(label, ", adjusted for alpha power"), "alpha",
      covariates = "alpha_adj_db"
    )$summary
  }
}

# save -----------------------------------------------------------------------------
write_csv(bind_rows(results), "./results/references.csv")

print(bind_rows(results) %>% select(analysis, metric, n_test, n_control, mu, mu_lower, mu_upper, p_below, problems), n = Inf)
