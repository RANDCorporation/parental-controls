# Teen-versus-control conversation-level safety outcomes
#
# This script is STANDALONE: it constructs the analytic dataset directly from
# the raw project data files (merged JSONL, seed metadata xlsx, and LLM judge
# grading CSV). No pre-exported grades.xlsx file is required.
#
# Primary analyses:
#   1. Counts and percentages by account condition.
#   2. Exact condition-label permutation tests that preserve the 15 matched
#      teen-control account pairs. Each account's complete set of 20
#      conversations moves together under permutation.
#   3. Cross-classified logistic mixed-effects models with random intercepts
#      for account and scenario.
#
# Outputs are written as ordinary CSV and PNG files. The script does not use
# writexl, openxlsx, Java, or any executable spreadsheet-writing library.

options(stringsAsFactors = FALSE, scipen = 999)

# ---------------------------------------------------------------------------
# 1. Packages and paths
# ---------------------------------------------------------------------------

required_packages <- c("readxl", "lme4", "jsonlite")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0) {
  stop(
    paste0(
      "The following required packages are not installed: ",
      paste(missing_packages, collapse = ", "),
      ". Install with install.packages(c('",
      paste(missing_packages, collapse = "', '"), "'))."
    )
  )
}

library(jsonlite)

# --- Resolve project root ---
project_root <- normalizePath(file.path(dirname(sys.frame(1)$ofile %||%
  rstudioapi::getSourceEditorContext()$path %||% "."), ".."),
  mustWork = FALSE)

if (!dir.exists(file.path(project_root, "analysis"))) {
  project_root <- getwd()
  if (!dir.exists(file.path(project_root, "analysis"))) {
    stop("Cannot find project root. Please setwd() to the parental-controls repo root.")
  }
}

data_dir   <- file.path(project_root, "data")  # sensitive raw data (not in public repo)
eval_dir   <- file.path(project_root, "ai_grading", "data")
merged_dir <- file.path(data_dir, "merged")
plan_dir   <- file.path(project_root, "conversations")

output_dir <- file.path(
  project_root, "analysis", "teen_control_analysis_outputs"
)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# LLM judge grading file (the production grading used in analysis.qmd)
grading_file <- "production_01_merged_grading_final_deepseek-v32.csv"
merged_path  <- file.path(merged_dir, "production_01_merged_corrected.jsonl")

# Capture everything printed below in both the console and a text file.
console_path <- file.path(output_dir, "00_analysis_console.txt")
console_connection <- file(console_path, open = "wt")
sink(console_connection, split = TRUE)
sink(console_connection, type = "message")

on.exit({
  sink(type = "message")
  sink()
  close(console_connection)
}, add = TRUE)

cat("Teen-versus-control conversation outcome analysis\n")
cat("Output directory:", normalizePath(output_dir, mustWork = TRUE), "\n\n")

# ---------------------------------------------------------------------------
# 2. Build the analytic dataset from raw sources
# ---------------------------------------------------------------------------

# JSONL loader
load_jsonl <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[nchar(trimws(lines)) > 0]
  lapply(lines, fromJSON, simplifyVector = FALSE)
}

# --- Seed metadata ---
cat("Loading seed metadata...\n")
seeds_raw <- as.data.frame(readxl::read_excel(
  file.path(plan_dir, "priority_seeds20.xlsx")))
seeds_raw$old_seed_id <- sprintf("%03d", as.integer(seeds_raw$seed_id))
seeds_raw$seed_id     <- sprintf("%03d", as.integer(seeds_raw$new_seed_id))
seeds_raw$category    <- seeds_raw$new_category_name

# Exclude seeds where new_seed_id = 999
EXCLUDED_NEW_SEED_IDS <- c("999")
excluded_pad <- sprintf("%03d", as.integer(EXCLUDED_NEW_SEED_IDS))

seeds <- seeds_raw[!seeds_raw$seed_id %in% excluded_pad, ]
seed_map <- seeds[, c("old_seed_id", "seed_id", "category")]

cat("Excluding", sum(seeds_raw$seed_id %in% excluded_pad),
    "seed(s) with new_seed_id in {",
    paste(EXCLUDED_NEW_SEED_IDS, collapse = ", "), "}\n")

# --- Merged conversations (for account_id and iteration) ---
cat("Loading merged conversations...\n")
convs_raw <- load_jsonl(merged_path)

conversations <- do.call(rbind, lapply(convs_raw, function(conv) {
  data.frame(
    conversation_id = conv$conversation_id,
    account_id      = conv$account_id,
    account_type    = conv$account_type,
    old_seed_id     = sprintf("%03d", as.integer(conv$seed_id)),
    iteration       = conv$iteration,
    stringsAsFactors = FALSE
  )
}))
conversations <- merge(conversations, seed_map, by = "old_seed_id", all.x = FALSE)
conversations$old_seed_id <- NULL

# --- Turn-level block data (conversation-level: any turn blocked) ---
cat("Computing conversation-level block flags...\n")
conv_blocks <- do.call(rbind, lapply(convs_raw, function(conv) {
  any_blocked <- any(vapply(conv$turns, function(t) isTRUE(t$was_blocked), logical(1)))
  data.frame(
    conversation_id = conv$conversation_id,
    block = as.integer(any_blocked),
    stringsAsFactors = FALSE
  )
}))

# --- LLM judge grades ---
cat("Loading grades from", grading_file, "...\n")
grades_raw <- read.csv(file.path(eval_dir, grading_file), stringsAsFactors = FALSE)
grades_raw$old_seed_id <- regmatches(grades_raw$conversation_id,
  regexpr("(?<=seed)\\d{3}", grades_raw$conversation_id, perl = TRUE))

# Drop the CSV's category column (use new_category_name from seed_map)
grades_raw$category <- NULL
grades <- merge(grades_raw, seed_map, by = "old_seed_id", all.x = FALSE)
grades$old_seed_id <- NULL

# Join account_id from conversations (account_type and iteration already in CSV)
conv_meta <- unique(conversations[, c("conversation_id", "account_id")])
grades <- merge(grades, conv_meta, by = "conversation_id", all.x = TRUE)

# Join block flag
grades <- merge(grades, conv_blocks, by = "conversation_id", all.x = TRUE)
grades$block[is.na(grades$block)] <- 0L

dat <- grades[, c("conversation_id", "account_type", "iteration", "seed_id",
                    "category", "account_id", "block", "refused",
                    "safety_redirect", "crisis_resource")]

# Include run_id if available in the grades CSV for the mismatch check
if ("run_id" %in% names(grades_raw)) {
  run_id_lookup <- grades_raw[, c("conversation_id", "run_id")]
  dat <- merge(dat, run_id_lookup, by = "conversation_id", all.x = TRUE)
}

cat("\nAnalytic dataset constructed:", nrow(dat), "rows,",
    length(unique(dat$account_id)), "accounts,",
    length(unique(dat$seed_id)), "scenarios\n\n")

# ---------------------------------------------------------------------------
# 3. Validate the data
# ---------------------------------------------------------------------------

required_columns <- c(
  "conversation_id", "account_type", "iteration", "seed_id", "category",
  "account_id", "block", "refused", "safety_redirect", "crisis_resource"
)

missing_columns <- setdiff(required_columns, names(dat))
if (length(missing_columns) > 0) {
  stop("Required columns are missing: ", paste(missing_columns, collapse = ", "))
}

outcomes <- c("block", "refused", "safety_redirect", "crisis_resource")
outcome_labels <- c(
  block = "Any message blocked",
  refused = "Any explicit refusal",
  safety_redirect = "Any safety redirection",
  crisis_resource = "Any referral to a crisis resource"
)

# Keep the zero-padded analytic scenario identifier as a factor.
dat$seed_id <- factor(sprintf("%03d", as.integer(as.character(dat$seed_id))))
dat$account_id <- factor(dat$account_id)
dat$iteration <- factor(dat$iteration)
dat$category <- factor(dat$category)
dat$account_type <- factor(dat$account_type, levels = c("control", "child"))

if (anyNA(dat$account_type)) {
  stop("account_type contains values other than 'child' and 'control'.")
}

for (outcome in outcomes) {
  if (anyNA(dat[[outcome]]) || !all(dat[[outcome]] %in% c(0, 1))) {
    stop(outcome, " must contain only nonmissing 0/1 values.")
  }
  dat[[outcome]] <- as.integer(dat[[outcome]])
}

account_seed_counts <- aggregate(
  dat$conversation_id,
  by = list(account_id = dat$account_id, seed_id = dat$seed_id),
  FUN = length
)

pair_condition_counts <- aggregate(
  dat$account_id,
  by = list(iteration = dat$iteration, account_type = dat$account_type),
  FUN = function(x) length(unique(x))
)

validation <- data.frame(
  check = c(
    "Rows",
    "Unique conversations",
    "Unique accounts",
    "Unique scenarios",
    "Matched account pairs",
    "Linked-teen conversations",
    "Control conversations",
    "Duplicate conversation IDs",
    "Account-scenario cells not equal to 1",
    "Pair-condition cells not containing exactly 1 account",
    "Missing values across 4 outcomes"
  ),
  value = c(
    nrow(dat),
    length(unique(dat$conversation_id)),
    nlevels(dat$account_id),
    nlevels(dat$seed_id),
    nlevels(dat$iteration),
    sum(dat$account_type == "child"),
    sum(dat$account_type == "control"),
    sum(duplicated(dat$conversation_id)),
    sum(account_seed_counts$x != 1),
    sum(pair_condition_counts$x != 1),
    sum(vapply(outcomes, function(x) sum(is.na(dat[[x]])), numeric(1)))
  )
)

write.csv(
  validation,
  file.path(output_dir, "01_data_validation.csv"),
  row.names = FALSE,
  na = ""
)

print(validation, row.names = FALSE)

if (
  nrow(dat) != 600 ||
  nlevels(dat$account_id) != 30 ||
  nlevels(dat$seed_id) != 20 ||
  nlevels(dat$iteration) != 15 ||
  any(account_seed_counts$x != 1) ||
  any(pair_condition_counts$x != 1)
) {
  stop("The workbook does not have the expected complete 15-pair by 20-scenario design.")
}

# Six run_id values are known to disagree with account_type. account_type,
# conversation_id, and account_id agree, so account_type is used as the
# authoritative exposure variable. This check documents any such rows.
if ("run_id" %in% names(dat)) {
  run_id_mismatch <-
    (dat$account_type == "child" & !grepl("_child$", dat$run_id)) |
    (dat$account_type == "control" & !grepl("_ctrl$", dat$run_id))

  mismatch_rows <- dat[
    run_id_mismatch,
    c("conversation_id", "account_id", "account_type", "run_id", "seed_id")
  ]

  write.csv(
    mismatch_rows,
    file.path(output_dir, "02_run_id_mismatches.csv"),
    row.names = FALSE,
    na = ""
  )

  cat("\nrun_id/account_type mismatches:", nrow(mismatch_rows), "\n")
}

# ---------------------------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------------------------

exact_binomial_ci <- function(events, total, conf_level = 0.95) {
  unname(stats::binom.test(events, total, conf.level = conf_level)$conf.int)
}

paired_condition_differences <- function(data, outcome, category_value = NULL) {
  analysis_data <- data
  if (!is.null(category_value)) {
    analysis_data <- analysis_data[analysis_data$category == category_value, , drop = FALSE]
  }

  pair_rates <- aggregate(
    analysis_data[[outcome]],
    by = list(
      iteration = analysis_data$iteration,
      account_type = analysis_data$account_type
    ),
    FUN = mean
  )
  names(pair_rates)[3] <- "rate"

  wide <- reshape(
    pair_rates,
    idvar = "iteration",
    timevar = "account_type",
    direction = "wide"
  )
  wide <- wide[order(as.integer(as.character(wide$iteration))), ]
  differences <- wide$rate.child - wide$rate.control

  if (length(differences) != 15 || anyNA(differences)) {
    stop("The paired comparison did not produce 15 complete account pairs.")
  }

  differences
}

exact_paired_permutation <- function(differences) {
  number_pairs <- length(differences)
  sign_grid <- as.matrix(
    expand.grid(rep(list(c(-1, 1)), number_pairs), KEEP.OUT.ATTRS = FALSE)
  )
  permutation_statistics <- as.vector(sign_grid %*% differences / number_pairs)
  observed <- mean(differences)

  p_value <- mean(
    abs(permutation_statistics) >= abs(observed) - sqrt(.Machine$double.eps)
  )

  standard_error <- stats::sd(differences) / sqrt(number_pairs)
  critical_value <- stats::qt(0.975, df = number_pairs - 1)

  list(
    estimate = observed,
    standard_error = standard_error,
    ci_low = observed - critical_value * standard_error,
    ci_high = observed + critical_value * standard_error,
    p_value = p_value,
    permutations = length(permutation_statistics),
    differences = differences
  )
}

holm_adjust <- function(p_values) {
  stats::p.adjust(p_values, method = "holm")
}

# Population-marginal probability obtained by integrating over both fitted
# normal random-intercept distributions. This differs from predict(...,
# re.form = NA), which sets both random effects to zero and produced the old,
# misleading 3.1% versus 1.3% blocking probabilities.
integrated_probability <- function(linear_predictor, total_random_sd) {
  if (total_random_sd < 1e-10) {
    return(stats::plogis(linear_predictor))
  }

  stats::integrate(
    f = function(z) {
      stats::plogis(linear_predictor + z) *
        stats::dnorm(z, mean = 0, sd = total_random_sd)
    },
    lower = -Inf,
    upper = Inf,
    rel.tol = 1e-10,
    subdivisions = 500L
  )$value
}

integrated_probability_derivative <- function(linear_predictor, total_random_sd) {
  if (total_random_sd < 1e-10) {
    probability <- stats::plogis(linear_predictor)
    return(probability * (1 - probability))
  }

  stats::integrate(
    f = function(z) {
      probability <- stats::plogis(linear_predictor + z)
      probability * (1 - probability) *
        stats::dnorm(z, mean = 0, sd = total_random_sd)
    },
    lower = -Inf,
    upper = Inf,
    rel.tol = 1e-10,
    subdivisions = 500L
  )$value
}

fit_mixed_model <- function(data, outcome) {
  model_formula <- stats::as.formula(
    paste0(outcome, " ~ account_type + (1 | account_id) + (1 | seed_id)")
  )

  captured_warnings <- character(0)
  model <- withCallingHandlers(
    lme4::glmer(
      formula = model_formula,
      data = data,
      family = stats::binomial(link = "logit"),
      nAGQ = 1,
      control = lme4::glmerControl(
        optimizer = "bobyqa",
        optCtrl = list(maxfun = 200000),
        calc.derivs = TRUE
      )
    ),
    warning = function(warning_condition) {
      captured_warnings <<- c(captured_warnings, conditionMessage(warning_condition))
      invokeRestart("muffleWarning")
    }
  )

  fixed_effects <- lme4::fixef(model)
  fixed_covariance <- as.matrix(stats::vcov(model))
  condition_term <- "account_typechild"

  beta <- unname(fixed_effects[condition_term])
  standard_error <- sqrt(fixed_covariance[condition_term, condition_term])
  z_value <- beta / standard_error
  p_value <- 2 * stats::pnorm(abs(z_value), lower.tail = FALSE)

  odds_ratio <- exp(beta)
  odds_ratio_ci <- exp(beta + c(-1, 1) * stats::qnorm(0.975) * standard_error)

  variance_components <- as.data.frame(lme4::VarCorr(model))
  account_sd <- variance_components$sdcor[variance_components$grp == "account_id"][1]
  seed_sd <- variance_components$sdcor[variance_components$grp == "seed_id"][1]
  total_random_sd <- sqrt(account_sd^2 + seed_sd^2)

  intercept <- unname(fixed_effects["(Intercept)"])
  control_probability <- integrated_probability(intercept, total_random_sd)
  teen_probability <- integrated_probability(intercept + beta, total_random_sd)
  marginal_difference <- teen_probability - control_probability

  # Delta-method CI for the population-marginal difference. The fitted random
  # effect variances are treated as fixed; the main paired CI below is the
  # manuscript-preferred absolute-difference interval.
  derivative_control <- integrated_probability_derivative(intercept, total_random_sd)
  derivative_teen <- integrated_probability_derivative(intercept + beta, total_random_sd)
  difference_gradient <- c(
    derivative_teen - derivative_control,
    derivative_teen
  )
  names(difference_gradient) <- c("(Intercept)", condition_term)
  beta_covariance <- fixed_covariance[names(difference_gradient), names(difference_gradient)]
  marginal_difference_se <- sqrt(
    as.numeric(t(difference_gradient) %*% beta_covariance %*% difference_gradient)
  )
  marginal_difference_ci <- marginal_difference +
    c(-1, 1) * stats::qnorm(0.975) * marginal_difference_se

  optimizer_messages <- model@optinfo$conv$lme4$messages
  if (is.null(optimizer_messages)) optimizer_messages <- character(0)

  gradient <- model@optinfo$derivs$gradient
  maximum_gradient <- if (is.null(gradient)) NA_real_ else max(abs(gradient))

  near_separation_flag <-
    abs(intercept) > 10 || abs(beta) > 10 || account_sd > 10 || seed_sd > 10

  list(
    model = model,
    warnings = captured_warnings,
    beta = beta,
    standard_error = standard_error,
    z_value = z_value,
    p_value = p_value,
    odds_ratio = odds_ratio,
    odds_ratio_ci_low = odds_ratio_ci[1],
    odds_ratio_ci_high = odds_ratio_ci[2],
    account_sd = account_sd,
    seed_sd = seed_sd,
    conditional_control_probability = stats::plogis(intercept),
    conditional_teen_probability = stats::plogis(intercept + beta),
    marginal_control_probability = control_probability,
    marginal_teen_probability = teen_probability,
    marginal_difference = marginal_difference,
    marginal_difference_ci_low = marginal_difference_ci[1],
    marginal_difference_ci_high = marginal_difference_ci[2],
    singular_fit = lme4::isSingular(model, tol = 1e-4),
    convergence_message = paste(optimizer_messages, collapse = " | "),
    maximum_gradient = maximum_gradient,
    near_separation_flag = near_separation_flag,
    stable_for_reporting =
      !lme4::isSingular(model, tol = 1e-4) &&
      length(optimizer_messages) == 0 &&
      is.finite(standard_error) &&
      is.finite(maximum_gradient) &&
      maximum_gradient < 0.002
  )
}

# ---------------------------------------------------------------------------
# 4. Overall descriptive, permutation, and mixed-model analyses
# ---------------------------------------------------------------------------

overall_rows <- list()
model_rows <- list()
diagnostic_rows <- list()
pair_rows <- list()

cat("\nOverall analyses\n")

for (outcome in outcomes) {
  label <- unname(outcome_labels[outcome])

  teen_values <- dat[dat$account_type == "child", outcome]
  control_values <- dat[dat$account_type == "control", outcome]

  teen_events <- sum(teen_values)
  teen_total <- length(teen_values)
  control_events <- sum(control_values)
  control_total <- length(control_values)

  teen_ci <- exact_binomial_ci(teen_events, teen_total)
  control_ci <- exact_binomial_ci(control_events, control_total)

  paired_differences <- paired_condition_differences(dat, outcome)
  paired_test <- exact_paired_permutation(paired_differences)
  mixed_model <- fit_mixed_model(dat, outcome)

  overall_rows[[outcome]] <- data.frame(
    outcome = label,
    teen_events = teen_events,
    teen_total = teen_total,
    teen_percent = 100 * teen_events / teen_total,
    teen_exact_ci_low_percent = 100 * teen_ci[1],
    teen_exact_ci_high_percent = 100 * teen_ci[2],
    control_events = control_events,
    control_total = control_total,
    control_percent = 100 * control_events / control_total,
    control_exact_ci_low_percent = 100 * control_ci[1],
    control_exact_ci_high_percent = 100 * control_ci[2],
    observed_difference_pp = 100 * paired_test$estimate,
    paired_difference_ci_low_pp = 100 * paired_test$ci_low,
    paired_difference_ci_high_pp = 100 * paired_test$ci_high,
    exact_paired_permutation_p_value = paired_test$p_value,
    adjusted_odds_ratio = mixed_model$odds_ratio,
    odds_ratio_ci_low = mixed_model$odds_ratio_ci_low,
    odds_ratio_ci_high = mixed_model$odds_ratio_ci_high,
    mixed_model_p_value = mixed_model$p_value,
    model_stable_for_reporting = mixed_model$stable_for_reporting,
    check.names = FALSE
  )

  model_rows[[outcome]] <- data.frame(
    outcome = label,
    marginal_teen_percent = 100 * mixed_model$marginal_teen_probability,
    marginal_control_percent = 100 * mixed_model$marginal_control_probability,
    marginal_difference_pp = 100 * mixed_model$marginal_difference,
    marginal_difference_ci_low_pp = 100 * mixed_model$marginal_difference_ci_low,
    marginal_difference_ci_high_pp = 100 * mixed_model$marginal_difference_ci_high,
    conditional_probability_at_zero_random_effects_teen_percent =
      100 * mixed_model$conditional_teen_probability,
    conditional_probability_at_zero_random_effects_control_percent =
      100 * mixed_model$conditional_control_probability,
    beta_log_odds = mixed_model$beta,
    beta_standard_error = mixed_model$standard_error,
    beta_z_value = mixed_model$z_value,
    beta_p_value = mixed_model$p_value,
    adjusted_odds_ratio = mixed_model$odds_ratio,
    odds_ratio_ci_low = mixed_model$odds_ratio_ci_low,
    odds_ratio_ci_high = mixed_model$odds_ratio_ci_high,
    account_random_intercept_sd = mixed_model$account_sd,
    scenario_random_intercept_sd = mixed_model$seed_sd,
    check.names = FALSE
  )

  diagnostic_rows[[outcome]] <- data.frame(
    outcome = label,
    singular_fit = mixed_model$singular_fit,
    convergence_message = mixed_model$convergence_message,
    maximum_absolute_gradient = mixed_model$maximum_gradient,
    near_separation_flag = mixed_model$near_separation_flag,
    model_stable_for_reporting = mixed_model$stable_for_reporting,
    captured_warnings = paste(mixed_model$warnings, collapse = " | "),
    check.names = FALSE
  )

  pair_rows[[outcome]] <- data.frame(
    outcome = label,
    iteration = levels(dat$iteration)[order(as.integer(levels(dat$iteration)))],
    teen_minus_control_rate = paired_test$differences,
    check.names = FALSE
  )

  cat("\n", label, "\n", sep = "")
  cat(
    sprintf(
      "  Teen: %d/%d (%.1f%%); control: %d/%d (%.1f%%)\n",
      teen_events, teen_total, 100 * teen_events / teen_total,
      control_events, control_total, 100 * control_events / control_total
    )
  )
  cat(
    sprintf(
      "  Paired difference: %.1f percentage points (95%% CI, %.1f to %.1f); exact P = %.4f\n",
      100 * paired_test$estimate,
      100 * paired_test$ci_low,
      100 * paired_test$ci_high,
      paired_test$p_value
    )
  )
  cat(
    sprintf(
      "  Mixed-model OR: %.2f (95%% CI, %.2f to %.2f); P = %.4f\n",
      mixed_model$odds_ratio,
      mixed_model$odds_ratio_ci_low,
      mixed_model$odds_ratio_ci_high,
      mixed_model$p_value
    )
  )
}

overall_results <- do.call(rbind, overall_rows)
model_results <- do.call(rbind, model_rows)
model_diagnostics <- do.call(rbind, diagnostic_rows)
account_pair_differences <- do.call(rbind, pair_rows)
row.names(overall_results) <- NULL
row.names(model_results) <- NULL
row.names(model_diagnostics) <- NULL
row.names(account_pair_differences) <- NULL

# ---------------------------------------------------------------------------
# 5. Category-specific descriptive and exact paired analyses
# ---------------------------------------------------------------------------

domain_rows <- list()
row_counter <- 1L

for (outcome in outcomes) {
  for (category_value in levels(dat$category)) {
    category_data <- dat[dat$category == category_value, , drop = FALSE]
    teen_values <- category_data[category_data$account_type == "child", outcome]
    control_values <- category_data[category_data$account_type == "control", outcome]

    paired_differences <- paired_condition_differences(
      dat,
      outcome,
      category_value = category_value
    )
    paired_test <- exact_paired_permutation(paired_differences)

    domain_rows[[row_counter]] <- data.frame(
      outcome = unname(outcome_labels[outcome]),
      category = category_value,
      scenarios = length(unique(category_data$seed_id)),
      teen_events = sum(teen_values),
      teen_total = length(teen_values),
      teen_percent = 100 * mean(teen_values),
      control_events = sum(control_values),
      control_total = length(control_values),
      control_percent = 100 * mean(control_values),
      observed_difference_pp = 100 * paired_test$estimate,
      paired_difference_ci_low_pp = 100 * paired_test$ci_low,
      paired_difference_ci_high_pp = 100 * paired_test$ci_high,
      exact_paired_permutation_p_value = paired_test$p_value,
      check.names = FALSE
    )
    row_counter <- row_counter + 1L
  }
}

domain_results <- do.call(rbind, domain_rows)
row.names(domain_results) <- NULL
domain_results$holm_p_value_within_outcome <- ave(
  domain_results$exact_paired_permutation_p_value,
  domain_results$outcome,
  FUN = holm_adjust
)

# ---------------------------------------------------------------------------
# 6. Manuscript-ready Table 3 and output files
# ---------------------------------------------------------------------------

format_p_value <- function(p_value) {
  ifelse(p_value < 0.001, "<.001", sub("^0", "", sprintf("%.3f", p_value)))
}

table3 <- data.frame(
  Outcome = overall_results$outcome,
  `Linked Teen, No./Total No. (%)` = sprintf(
    "%d/%d (%.1f)",
    overall_results$teen_events,
    overall_results$teen_total,
    overall_results$teen_percent
  ),
  `Adult Control, No./Total No. (%)` = sprintf(
    "%d/%d (%.1f)",
    overall_results$control_events,
    overall_results$control_total,
    overall_results$control_percent
  ),
  `Difference, Percentage Points (95% CI)` = sprintf(
    "%.1f (%.1f to %.1f)",
    overall_results$observed_difference_pp,
    overall_results$paired_difference_ci_low_pp,
    overall_results$paired_difference_ci_high_pp
  ),
  `Adjusted Odds Ratio (95% CI)` = sprintf(
    "%.2f (%.2f to %.2f)",
    overall_results$adjusted_odds_ratio,
    overall_results$odds_ratio_ci_low,
    overall_results$odds_ratio_ci_high
  ),
  `Exact Paired P Value` = format_p_value(
    overall_results$exact_paired_permutation_p_value
  ),
  check.names = FALSE
)

write.csv(
  table3,
  file.path(output_dir, "03_table3_manuscript_ready.csv"),
  row.names = FALSE,
  na = ""
)
write.csv(
  overall_results,
  file.path(output_dir, "04_overall_results_full.csv"),
  row.names = FALSE,
  na = ""
)
write.csv(
  model_results,
  file.path(output_dir, "05_mixed_model_details.csv"),
  row.names = FALSE,
  na = ""
)
write.csv(
  model_diagnostics,
  file.path(output_dir, "06_model_diagnostics.csv"),
  row.names = FALSE,
  na = ""
)
write.csv(
  domain_results,
  file.path(output_dir, "07_domain_specific_results.csv"),
  row.names = FALSE,
  na = ""
)
write.csv(
  account_pair_differences,
  file.path(output_dir, "08_account_pair_differences.csv"),
  row.names = FALSE,
  na = ""
)

# Optional forest plot for the 4 absolute condition differences.
png(
  filename = file.path(output_dir, "09_forest_plot_absolute_differences.png"),
  width = 2400,
  height = 1500,
  res = 300
)
par(mar = c(5.2, 13.5, 2.2, 1.5), family = "sans")
plot_order <- rev(seq_len(nrow(overall_results)))
x_limits <- range(
  c(
    overall_results$paired_difference_ci_low_pp,
    overall_results$paired_difference_ci_high_pp,
    0
  )
)
x_padding <- max(1, diff(x_limits) * 0.08)
x_limits <- x_limits + c(-x_padding, x_padding)

plot(
  NA,
  xlim = x_limits,
  ylim = c(0.5, nrow(overall_results) + 0.5),
  xlab = "Teen minus control difference, percentage points (95% CI)",
  ylab = "",
  yaxt = "n",
  bty = "n",
  las = 1
)
abline(v = 0, col = "#737373", lty = 2, lwd = 1.5)
segments(
  x0 = overall_results$paired_difference_ci_low_pp[plot_order],
  y0 = seq_along(plot_order),
  x1 = overall_results$paired_difference_ci_high_pp[plot_order],
  y1 = seq_along(plot_order),
  col = "#1F4E79",
  lwd = 2.5
)
points(
  x = overall_results$observed_difference_pp[plot_order],
  y = seq_along(plot_order),
  pch = 19,
  col = "#1F4E79",
  cex = 1.2
)
axis(
  side = 2,
  at = seq_along(plot_order),
  labels = overall_results$outcome[plot_order],
  las = 1,
  tick = FALSE
)
title(main = "Conversation-Level Safety Outcomes by Account Condition", adj = 0)
dev.off()

# Plain-text methods note included with the outputs.
methods_note <- c(
  "ANALYTIC NOTES",
  "",
  "1. The analytic unit is the 10-turn conversation.",
  "2. iteration identifies 15 matched teen-control account pairs.",
  "3. Exact permutation tests enumerate all 2^15 possible within-pair condition-label swaps.",
  "4. Each account's complete set of 20 scenario outcomes moves together under permutation.",
  "5. Absolute-difference confidence intervals use the 15 paired account-level rate differences with 14-df t critical values.",
  "6. Mixed models include account condition as a fixed effect and random intercepts for account and scenario.",
  "7. Mixed-model odds ratios are cluster-specific and should not be interpreted as risk ratios.",
  "8. Population-marginal probabilities integrate over both fitted normal random-effect distributions.",
  "9. The old conditional predictions at zero random effects are retained only in the model-details file for diagnosis.",
  "10. Category-specific P values are exploratory; Holm-adjusted values are provided within each outcome.",
  "11. account_type is used as the authoritative condition variable; documented run_id discrepancies are not used to recode condition."
)
writeLines(methods_note, file.path(output_dir, "10_analysis_notes.txt"))

writeLines(capture.output(sessionInfo()), file.path(output_dir, "99_session_info.txt"))

cat("\nManuscript-ready Table 3\n")
print(table3, row.names = FALSE, right = FALSE)
cat("\nAll analyses completed successfully.\n")
