# SCoRE versus concentration bounds, with +/- 2 Monte Carlo standard errors.
# Usage: Rscript simulation/plot_wsr_concentration.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_wsr_concentration", "wsr_concentration_comparison.pdf")

methods <- c(score_methods, "hoeffding", "rademacher")
labels <- c(score_method_labels, "Hoeffding", "Rademacher")
palette <- colours[c("green", "yellow", "red", "blue", "light_blue")]
linetypes <- c("solid", "solid", "solid", "dashed", "dotted")

raw <- read_raw(paths$input, "setting_[1-6]")
check_raw(raw, required = c("setting", "seed", "alpha", "method", "wsr", "fraction_selected",
                            "grid_size", "rad_draws", "rad_correction", "cost_bound", "target",
                            "calibration", "delta_fraction", "expectation_margin", "risk_bound", "certificate"),
          finite = c("wsr", "fraction_selected"), keys = c("setting", "seed", "alpha", "method"))
if (!all(raw$target == "WSR") || !all(raw$rad_correction == "mcdiarmid_split_v1")) {
  stop("Unexpected concentration configuration.")
}
common <- c("calibration", "pac_delta", "delta_fraction", "expectation_margin",
            "risk_bound", "certificate", "grid_size", "rad_draws", "rad_correction")
check_same(raw, common)
baselines <- raw[raw$method %in% c("hoeffding", "rademacher"), ]
if (!all(c("beta", "delta", "expected_risk_bound") %in% names(raw)) ||
    anyNA(baselines[c("beta", "delta")])) stop("Missing baseline calibration levels.")
if (all(raw$calibration == "expected")) {
  budget <- (1-baselines$delta)*baselines$beta + baselines$delta*baselines$risk_bound
  if (anyNA(baselines$expected_risk_bound) ||
      any(abs(budget-baselines$expected_risk_bound) > 1e-12) ||
      any(budget > baselines$alpha + 1e-12) || !all(raw$certificate == "conditional_loss")) {
    stop("Invalid PAC-to-expectation conversion.")
  }
}
if (!setequal(raw$setting, 1:6) || !setequal(raw$method, methods)) {
  stop("Expected all six settings and the five comparison methods.")
}
check_panels(raw, "setting", c(design_columns, common, "cost_bound", "cost_lower_bound"),
             grid = "alpha", curves = methods)

summary <- summarize_metrics(raw, c("setting", "alpha", "method"), c("wsr", "fraction_selected")) %>%
  mutate(method = factor(method, levels = methods),
         panel = factor(setting, levels = 1:6, labels = panel_labels))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "alpha", curve = "method", palette, labels,
              linetypes = linetypes) +
    scale_x_continuous(breaks = c(0.1, 0.3, 0.5)) +
    theme(legend.spacing.x = grid::unit(0.15, "lines"))
}
risk_plot <- draw_behind(draw("wsr", "Realized WSR"),
                         geom_abline(intercept = 0, slope = 1, colour = "grey", linewidth = 0.5))
selection_plot <- draw("fraction_selected", "Fraction selected") + labs(x = "WSR target level $\\alpha$")
save_simulation_plot(list(risk_plot, selection_plot), paths$output, project_root, width = 14.5)
