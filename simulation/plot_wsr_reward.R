# Reward-score comparison with shaded +/- 2 Monte Carlo standard errors.
# Usage: Rscript simulation/plot_wsr_reward.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_wsr_reward", "wsr_reward_comparison.pdf")

scores <- c("loss", "cost", "reward", "cost_reward")
labels <- c("$\\hat{\\ell}$", "$\\hat{\\ell}-\\alpha c$",
            "$\\hat{\\ell}/\\hat{r}$", "$(\\hat{\\ell}-\\alpha c)/\\hat{r}$")
palette <- colours[c("green", "blue", "yellow", "red")]
metrics <- c("wsr", "fraction_selected", "avg_reward")

raw <- read_raw(paths$input, "reward_setting_[1-6]", add_legacy_metadata)
raw$fraction_selected <- raw$percent_selected / 100
check_raw(raw, required = c("setting", "seed", "alpha", "score", "wsr", "percent_selected",
                            "avg_reward", "cost_mode", "cost_design", "cost_features"),
          finite = metrics, keys = c("setting", "seed", "alpha", "score"))
if (!all(raw$setting %in% 1:6) || !setequal(raw$score, scores)) {
  stop("Expected settings in 1:6 and the four comparison scores.")
}
# Here score identifies the curve, so it is not part of the configuration.
common <- c("sigma", "dim", "tau", "ntrain", "ncalib", "ntest", "trees",
            "reward", "reward_floor", "boosting", "cost_features")
check_same(raw, common)
check_panels(raw, "setting", c(setdiff(design_columns, "score"), common), grid = "alpha", curves = scores)

summary <- summarize_metrics(raw, c("setting", "alpha", "score"), metrics) %>%
  mutate(score = factor(score, levels = scores),
         panel = factor(setting, levels = 1:6, labels = panel_labels))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "alpha", curve = "score", palette, labels,
              linetypes = c("solid", "dashed", "solid", "dashed"),
              legend_text = 15, legend_key_width = 2) +
    scale_x_continuous(breaks = c(0.1, 0.3, 0.5)) +
    guides(linetype = guide_legend(nrow = 1)) +
    theme(legend.spacing.x = grid::unit(0.4, "lines"))
}
wsr_plot <- draw_behind(draw("wsr", "Realized WSR"),
                        geom_abline(intercept = 0, slope = 1, colour = "grey", linewidth = 0.5))
selection_plot <- draw("fraction_selected", "Fraction selected")
# avg_reward is already sum(selected rewards) / number of test units.
reward_plot <- draw("avg_reward", "Average reward") + labs(x = "WSR target level $\\alpha$")
settings <- sort(unique(raw$setting))
cat("Plotted settings:", paste(settings, collapse = ", "), "\n")
cat("Predictor inputs:", if (raw$cost_features[1]) "X and c(X)" else "X only", "\n")
save_simulation_plot(list(wsr_plot, selection_plot, reward_plot), paths$output, project_root,
                     width = max(10.5, 14.5 * length(settings) / 6), height = 8.2)
