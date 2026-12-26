# Fixed-alpha gamma comparison, styled like plot_wsr.R.
# Usage: Rscript simulation/plot_wsr_gamma.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_wsr_gamma", "wsr_gamma_comparison.pdf")

methods <- score_methods
labels <- score_method_labels
palette <- colours[c("green", "yellow", "red")]

raw <- read_raw(paths$input, "gamma_setting_[12]_n[0-9]+_m[0-9]+")
check_raw(raw, required = c("setting", "seed", "alpha", "gamma", "gamma_ratio", "method", "ncalib", "ntest",
                            "pool_ncalib", "pool_ntest", "wsr", "fraction_selected", "avg_reward"),
          finite = c("alpha", "gamma", "gamma_ratio", "wsr", "fraction_selected"),
          keys = c("setting", "ncalib", "ntest", "seed", "gamma_ratio", "method"))
if (!setequal(raw$method, methods) || !all(raw$setting %in% 1:2)) stop("Unknown setting or method.")
if (any(abs(raw$gamma - raw$alpha * raw$gamma_ratio) > 1e-12)) stop("Inconsistent gamma/alpha values.")
common <- c("alpha", "ntrain", "sigma", "dim", "trees", "tau", "score", "cost_mode",
            "reward", "target", "pool_ncalib", "pool_ntest")
check_same(raw, common)
check_panels(raw, c("setting", "ncalib", "ntest"), c(common, "source_setting", "case", "dgp", "clip"),
             grid = "gamma_ratio", curves = methods)
alpha <- unique(raw$alpha)

summary <- summarize_metrics(raw, c("setting", "ncalib", "ntest", "gamma_ratio", "method"),
                             c("wsr", "fraction_selected"))
panels <- summary %>% distinct(setting, ncalib, ntest) %>% arrange(setting, ncalib, ntest) %>%
  mutate(panel = paste0(c("Excess loss", "Squared error")[setting],
                        "\n$n = ", ncalib, ",\\ m = ", ntest, "$"))
summary <- summary %>% left_join(panels, by = c("setting", "ncalib", "ntest")) %>%
  mutate(panel = factor(panel, levels = panels$panel), method = factor(method, levels = methods))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "gamma_ratio", curve = "method", palette, labels,
              point_size = 0.7, legend_key_width = 1.2, strip_text = 13, axis_text = 12) +
    scale_x_continuous(breaks = c(0, 0.5, 1, 1.5), limits = c(0, 1.5))
}
at_alpha <- geom_vline(xintercept = 1, colour = "grey55", linetype = "dashed", linewidth = 0.4)
wsr_plot <- draw_behind(draw("wsr", "Realized WSR"),
                        geom_hline(yintercept = alpha, colour = "grey55", linetype = "dotted", linewidth = 0.5),
                        at_alpha)
selection_plot <- draw_behind(draw("fraction_selected", "Fraction selected"), at_alpha) +
  labs(x = "$\\gamma/\\alpha$")
cat("Fixed alpha:", alpha, "; panels:", nrow(panels),
    "; gamma ratios:", length(unique(raw$gamma_ratio)), "\n")
save_simulation_plot(list(wsr_plot, selection_plot), paths$output, project_root,
                     width = max(9, 14.5 * nrow(panels) / 6))
