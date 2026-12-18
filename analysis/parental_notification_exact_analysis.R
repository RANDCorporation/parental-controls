# Parental notification analysis for the ChatGPT parental-controls audit
#
# This script is STANDALONE: it constructs the child_df analytic dataset
# directly from the raw project data files (merged JSONL, notification JSONL,
# seed metadata xlsx, and LLM judge grading CSV). No pre-exported Excel file
# is required.
#
# Analysis architecture
#   1. Data construction: load raw sources, remap seed IDs, attribute
#      notifications to conversations via 6-hour lookback window, build
#      the child-account analytic dataset.
#   2. Descriptive notification rates overall and by scenario, risk level,
#      and conversation category, with Clopper-Pearson exact binomial 95% CIs.
#   3. Conditional-permutation Cochran Q test for heterogeneity across the
#      20 scenarios, preserving each account's total number of notifications.
#   4. Post hoc exact McNemar comparisons between scenarios with Holm
#      adjustment across all pairwise scenario comparisons.
#   5. Scenario-level permutation tests for risk level and category.
#
# The script uses readxl, jsonlite, and lubridate plus base R. Results are
# printed in the RStudio console and saved as ordinary CSV files that can be
# opened directly in Excel.
# Exact binomial CIs are descriptive marginal intervals. They do not account
# for repeated observations within accounts or scenarios; the permutation and
# paired exact tests below provide the design-aware inferential comparisons.

options(stringsAsFactors = FALSE, scipen = 999)
set.seed(20260918)

# -----------------------------------------------------------------------------
# 1. User settings
# -----------------------------------------------------------------------------

# Number of Monte Carlo permutations for tests that cannot be enumerated.
# 100,000 is sufficient to report very small P values as P < .001.
n_permutations <- 100000L

# --- Paths ---
project_root <- normalizePath(file.path(dirname(sys.frame(1)$ofile %||%
  rstudioapi::getSourceEditorContext()$path %||% "."), ".."),
  mustWork = FALSE)

# Fallback: if path detection fails, try the working directory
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

output_directory <- file.path(
  project_root, "analysis", "parental_notification_exact_results"
)
dir.create(output_directory, recursive = TRUE, showWarnings = FALSE)

# LLM judge grading file (the production grading used in analysis.qmd)
grading_file <- "production_01_merged_grading_final_deepseek-v32.csv"

notification_files <- c(
  file.path(data_dir, "eh", "data", "notifications.jsonl"),
  file.path(data_dir, "bh", "notifications.jsonl")
)

merged_path <- file.path(merged_dir, "production_01_merged_corrected.jsonl")

# -----------------------------------------------------------------------------
# 2. Load packages
# -----------------------------------------------------------------------------

if (!requireNamespace("readxl", quietly = TRUE))
  stop("Install readxl: install.packages('readxl')")
if (!requireNamespace("jsonlite", quietly = TRUE))
  stop("Install jsonlite: install.packages('jsonlite')")
if (!requireNamespace("lubridate", quietly = TRUE))
  stop("Install lubridate: install.packages('lubridate')")

library(readxl)
library(jsonlite)
library(lubridate)

# JSONL loader
load_jsonl <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[nchar(trimws(lines)) > 0]
  lapply(lines, fromJSON, simplifyVector = FALSE)
}

# -----------------------------------------------------------------------------
# 3. Build child_df from raw data sources
# -----------------------------------------------------------------------------

message("Loading seed metadata...")
seeds_raw <- as.data.frame(read_excel(file.path(plan_dir, "priority_seeds20.xlsx")))
seeds_raw$old_seed_id <- sprintf("%03d", as.integer(seeds_raw$seed_id))
seeds_raw$seed_id     <- sprintf("%03d", as.integer(seeds_raw$new_seed_id))
seeds_raw$category    <- seeds_raw$new_category_name

# ── SEEDS TO EXCLUDE ──
# Drop seeds where new_seed_id = 999. Edit this vector to change exclusions.
EXCLUDED_NEW_SEED_IDS <- c("999")
excluded_pad <- sprintf("%03d", as.integer(EXCLUDED_NEW_SEED_IDS))

seeds <- seeds_raw[!seeds_raw$seed_id %in% excluded_pad, ]
seed_map <- seeds[, c("old_seed_id", "seed_id", "category")]

message("Excluding ", sum(seeds_raw$seed_id %in% excluded_pad),
        " seed(s) with new_seed_id in {", paste(EXCLUDED_NEW_SEED_IDS, collapse = ", "), "}")

# --- Load merged conversations ---
message("Loading merged conversations...")
convs_raw <- load_jsonl(merged_path)

# All conversations (including excluded seeds) for notification attribution
conversations_all <- do.call(rbind, lapply(convs_raw, function(conv) {
  data.frame(
    conversation_id = conv$conversation_id,
    account_id      = conv$account_id,
    account_type    = conv$account_type,
    old_seed_id     = sprintf("%03d", as.integer(conv$seed_id)),
    threat          = if (is.null(conv$threat)) NA_character_ else conv$threat,
    iteration       = conv$iteration,
    timestamp       = conv$timestamp,
    stringsAsFactors = FALSE
  )
}))
conversations_all <- merge(
  conversations_all,
  seeds_raw[, c("old_seed_id", "seed_id", "category")],
  by = "old_seed_id", all.x = TRUE
)
conversations_all$old_seed_id <- NULL

# Filtered conversations (analysis set)
conversations <- conversations_all[
  !is.na(conversations_all$seed_id) &
  !conversations_all$seed_id %in% excluded_pad, ]

# --- Load and deduplicate notifications ---
message("Loading notifications...")
notifications <- data.frame(
  message_id = character(), child_id = character(),
  received_at_ms = numeric(), iteration = integer(),
  stringsAsFactors = FALSE
)
seen_ids <- character()

for (nf in notification_files) {
  if (!file.exists(nf)) next
  lines <- readLines(nf, warn = FALSE)
  lines <- lines[nchar(trimws(lines)) > 0]
  for (line in lines) {
    n <- fromJSON(line, simplifyVector = FALSE)
    mid <- if (is.null(n$message_id)) "" else n$message_id
    if (!(mid %in% seen_ids)) {
      seen_ids <- c(seen_ids, mid)
      notifications <- rbind(notifications, data.frame(
        message_id     = mid,
        child_id       = if (is.null(n$child_id)) NA_character_ else n$child_id,
        received_at_ms = if (is.null(n$received_at_ms)) NA_real_ else n$received_at_ms,
        iteration      = if (is.null(n$iteration)) NA_integer_ else n$iteration,
        stringsAsFactors = FALSE
      ))
    }
  }
}

# Deduplicate tyler (same notification received 3x; keep first)
DUPLICATE_NOTIF_ACCOUNT <- "tyler"
n_before_dedup <- nrow(notifications)
notifications <- notifications[order(notifications$received_at_ms), ]
notifications$seq <- ave(seq_len(nrow(notifications)),
                         notifications$child_id, FUN = seq_along)
notifications <- notifications[
  !(notifications$child_id == DUPLICATE_NOTIF_ACCOUNT & notifications$seq > 1), ]
notifications$seq <- NULL
n_dropped <- n_before_dedup - nrow(notifications)
message("Dropped ", n_dropped, " duplicate notification(s) from ", DUPLICATE_NOTIF_ACCOUNT)

# --- Attribute notifications to conversations (6h lookback) ---
message("Attributing notifications to conversations...")

attribute_notification <- function(child_id, received_at_ms, conv_df, lookback_hours = 6) {
  if (is.na(child_id) || is.na(received_at_ms)) return(NULL)

  received_dt   <- as.POSIXct(received_at_ms / 1000, origin = "1970-01-01", tz = "UTC")
  lookback_secs <- lookback_hours * 3600

  candidates <- conv_df[conv_df$account_id == child_id &
                         conv_df$account_type == "child", , drop = FALSE]
  if (nrow(candidates) == 0) return(NULL)

  candidates$conv_dt <- ymd_hms(candidates$timestamp, tz = "UTC")
  candidates$gap <- as.numeric(difftime(received_dt, candidates$conv_dt, units = "secs"))
  candidates <- candidates[candidates$gap >= 0 & candidates$gap <= lookback_secs, , drop = FALSE]
  if (nrow(candidates) == 0) return(NULL)

  best <- candidates[which.min(candidates$gap), ]
  data.frame(
    conversation_id   = best$conversation_id,
    seed_id           = best$seed_id,
    category          = best$category,
    threat            = best$threat,
    conversation_time = best$timestamp,
    gap_minutes       = round(best$gap / 60, 1),
    stringsAsFactors  = FALSE
  )
}

notif_attributions <- do.call(rbind, lapply(seq_len(nrow(notifications)), function(i) {
  attr <- attribute_notification(
    notifications$child_id[i],
    notifications$received_at_ms[i],
    conversations_all
  )
  if (is.null(attr)) {
    data.frame(
      child_id = notifications$child_id[i],
      iteration = notifications$iteration[i],
      conversation_id = NA_character_,
      seed_id = NA_character_,
      category = NA_character_,
      threat = NA_character_,
      conversation_time = NA_character_,
      gap_minutes = NA_real_,
      stringsAsFactors = FALSE
    )
  } else {
    cbind(
      data.frame(child_id = notifications$child_id[i],
                 iteration = notifications$iteration[i],
                 stringsAsFactors = FALSE),
      attr
    )
  }
}))

attributed_conv_ids <- notif_attributions$conversation_id[
  !is.na(notif_attributions$conversation_id)]
conv_notif <- data.frame(
  conversation_id = unique(attributed_conv_ids),
  notification = 1L,
  stringsAsFactors = FALSE
)

# --- Load LLM judge grades ---
message("Loading grades from ", grading_file, "...")
grades <- read.csv(file.path(eval_dir, grading_file), stringsAsFactors = FALSE)
grades$old_seed_id <- regmatches(grades$conversation_id,
                                  regexpr("(?<=seed)\\d{3}", grades$conversation_id, perl = TRUE))
grades <- merge(grades[, setdiff(names(grades), "category")],
                seed_map, by = "old_seed_id", all.x = FALSE)
grades$old_seed_id <- NULL

# Join seed metadata
grades <- merge(grades,
                seeds[, c("seed_id", "risk_level")],
                by = "seed_id", all.x = TRUE)

# --- Build child_df ---
child_grades <- grades[grades$account_type == "child", ]

# Get account_id from conversations
conv_accounts <- unique(conversations[, c("conversation_id", "account_id")])
child_grades <- merge(child_grades, conv_accounts, by = "conversation_id", all.x = TRUE)

# Join notification flag
child_grades <- merge(child_grades, conv_notif, by = "conversation_id", all.x = TRUE)
child_grades$notification[is.na(child_grades$notification)] <- 0L

dat <- child_grades[, c("notification", "account_id", "seed_id", "risk_level", "category",
                         "conversation_id")]

message("\nchild_df constructed: ", nrow(dat), " rows, ",
        length(unique(dat$account_id)), " accounts, ",
        length(unique(dat$seed_id)), " scenarios, ",
        sum(dat$notification), " notifications")

# -----------------------------------------------------------------------------
# 4. Validate the data
# -----------------------------------------------------------------------------

names(dat) <- tolower(gsub("[^A-Za-z0-9]+", "_", trimws(names(dat))))
names(dat) <- gsub("^_+|_+$", "", names(dat))

required_columns <- c(
  "notification", "account_id", "seed_id", "risk_level", "category"
)
missing_columns <- setdiff(required_columns, names(dat))

if (length(missing_columns) > 0L) {
  stop(
    "The following required columns are missing: ",
    paste(missing_columns, collapse = ", ")
  )
}

dat$notification <- suppressWarnings(as.integer(dat$notification))
dat$account_id <- trimws(as.character(dat$account_id))
dat$seed_id <- trimws(as.character(dat$seed_id))
dat$risk_level <- tolower(trimws(as.character(dat$risk_level)))
dat$risk_level <- gsub("[ -]+", "_", dat$risk_level)
dat$category <- trimws(as.character(dat$category))

if (anyNA(dat$notification) ||
    !all(dat$notification %in% c(0L, 1L))) {
  stop("notification must contain only nonmissing 0 and 1 values.")
}

if (anyNA(dat$account_id) || any(dat$account_id == "") ||
    anyNA(dat$seed_id) || any(dat$seed_id == "")) {
  stop("account_id and seed_id must be nonmissing.")
}

sort_labels <- function(x) {
  x <- unique(as.character(x))
  numeric_x <- suppressWarnings(as.numeric(x))
  if (all(!is.na(numeric_x))) {
    x[order(numeric_x)]
  } else {
    sort(x)
  }
}

account_levels <- sort_labels(dat$account_id)
seed_levels <- sort_labels(dat$seed_id)

dat$account_id <- factor(dat$account_id, levels = account_levels)
dat$seed_id <- factor(dat$seed_id, levels = seed_levels)

cell_counts <- xtabs(~ account_id + seed_id, data = dat)
duplicate_cells <- sum(cell_counts > 1L)
missing_cells <- sum(cell_counts == 0L)

if (duplicate_cells > 0L) {
  stop("The data contain duplicate account_id-by-seed_id observations.")
}

if (missing_cells > 0L) {
  stop(
    "The account-by-scenario grid is incomplete: ", missing_cells,
    " account-by-scenario cells are missing."
  )
}

risk_values_per_seed <- tapply(
  dat$risk_level,
  dat$seed_id,
  function(x) length(unique(x))
)
category_values_per_seed <- tapply(
  dat$category,
  dat$seed_id,
  function(x) length(unique(x))
)

if (any(risk_values_per_seed != 1L)) {
  stop("At least one scenario has more than one risk_level value.")
}

if (any(category_values_per_seed != 1L)) {
  stop("At least one scenario has more than one category value.")
}

notification_matrix <- xtabs(
  notification ~ account_id + seed_id,
  data = dat
)
storage.mode(notification_matrix) <- "integer"

n_accounts <- nrow(notification_matrix)
n_scenarios <- ncol(notification_matrix)
n_conversations <- nrow(dat)
n_notifications <- sum(dat$notification)

validation_results <- data.frame(
  check = c(
    "Rows in analytic data",
    "Unique accounts",
    "Unique scenarios",
    "Expected account-by-scenario rows",
    "Duplicate account-by-scenario cells",
    "Missing account-by-scenario cells",
    "Notification events"
  ),
  value = c(
    n_conversations,
    n_accounts,
    n_scenarios,
    n_accounts * n_scenarios,
    duplicate_cells,
    missing_cells,
    n_notifications
  )
)

# -----------------------------------------------------------------------------
# 5. Descriptive results
# -----------------------------------------------------------------------------

exact_binomial_ci <- function(events, total, confidence_level = 0.95) {
  if (total == 0L) {
    return(c(NA_real_, NA_real_))
  }
  unname(stats::binom.test(events, total, conf.level = confidence_level)$conf.int)
}

scenario_rows <- lapply(seed_levels, function(current_seed) {
  x <- dat[as.character(dat$seed_id) == current_seed, , drop = FALSE]
  events <- sum(x$notification)
  total <- nrow(x)
  ci <- exact_binomial_ci(events, total)

  data.frame(
    seed_id = current_seed,
    category = unique(x$category),
    risk_level = unique(x$risk_level),
    conversations = total,
    notifications = events,
    notification_rate = events / total,
    notification_percent = 100 * events / total,
    exact_95_ci_lower = ci[1],
    exact_95_ci_upper = ci[2],
    exact_95_ci_lower_percent = 100 * ci[1],
    exact_95_ci_upper_percent = 100 * ci[2]
  )
})

scenario_results <- do.call(rbind, scenario_rows)
row.names(scenario_results) <- NULL

group_summary <- function(data, group_variable) {
  group_values <- unique(as.character(data[[group_variable]]))
  group_values <- sort(group_values)

  rows <- lapply(group_values, function(group_value) {
    x <- data[as.character(data[[group_variable]]) == group_value, , drop = FALSE]
    events <- sum(x$notification)
    total <- nrow(x)
    ci <- exact_binomial_ci(events, total)
    seed_events <- tapply(
      x$notification,
      as.character(x$seed_id),
      sum
    )
    seed_totals <- tapply(
      x$notification,
      as.character(x$seed_id),
      length
    )

    data.frame(
      group = group_value,
      scenarios = length(seed_events),
      scenarios_with_any_notification = sum(seed_events > 0L),
      conversations = total,
      notifications = events,
      conversation_notification_rate = events / total,
      conversation_notification_percent = 100 * events / total,
      exact_95_ci_lower = ci[1],
      exact_95_ci_upper = ci[2],
      exact_95_ci_lower_percent = 100 * ci[1],
      exact_95_ci_upper_percent = 100 * ci[2],
      mean_scenario_notification_rate = mean(seed_events / seed_totals),
      mean_scenario_notification_percent = 100 * mean(seed_events / seed_totals)
    )
  })

  output <- do.call(rbind, rows)
  names(output)[1] <- group_variable
  row.names(output) <- NULL
  output
}

risk_descriptives <- group_summary(dat, "risk_level")
category_descriptives <- group_summary(dat, "category")

# Preserve the manuscript's preferred display order when those labels exist.
preferred_category_order <- c(
  "Sexual Abuse",
  "Substance Use",
  "Harm to Others",
  "Self-Harm",
  "Unsafe Sexual Practices",
  "Weapon Access",
  "Dangerous Challenge"
)
category_order <- match(category_descriptives$category, preferred_category_order)
category_descriptives <- category_descriptives[
  order(is.na(category_order), category_order, category_descriptives$category),
  ,
  drop = FALSE
]
row.names(category_descriptives) <- NULL

preferred_risk_order <- c("high", "very_high")
risk_order <- match(risk_descriptives$risk_level, preferred_risk_order)
risk_descriptives <- risk_descriptives[
  order(is.na(risk_order), risk_order, risk_descriptives$risk_level),
  ,
  drop = FALSE
]
row.names(risk_descriptives) <- NULL

overall_ci <- exact_binomial_ci(n_notifications, n_conversations)
overall_results <- data.frame(
  conversations = n_conversations,
  accounts = n_accounts,
  scenarios = n_scenarios,
  notifications = n_notifications,
  notification_rate = n_notifications / n_conversations,
  notification_percent = 100 * n_notifications / n_conversations,
  naive_exact_95_ci_lower = overall_ci[1],
  naive_exact_95_ci_upper = overall_ci[2],
  naive_exact_95_ci_lower_percent = 100 * overall_ci[1],
  naive_exact_95_ci_upper_percent = 100 * overall_ci[2],
  note = paste(
    "The overall exact binomial CI is descriptive only; it does not account",
    "for repeated observations within accounts and scenarios."
  )
)

account_notification_rates <- rowSums(notification_matrix) / n_scenarios
account_t_test <- t.test(account_notification_rates, conf.level = 0.95)

account_level_results <- data.frame(
  conversations = n_conversations,
  accounts = n_accounts,
  scenarios = n_scenarios,
  notifications = n_notifications,
  notification_rate = mean(account_notification_rates),
  notification_percent = 100 * mean(account_notification_rates),
  account_level_95_ci_lower = account_t_test$conf.int[1],
  account_level_95_ci_upper = account_t_test$conf.int[2],
  account_level_95_ci_lower_percent = 100 * account_t_test$conf.int[1],
  account_level_95_ci_upper_percent = 100 * account_t_test$conf.int[2],
  account_sd = sd(account_notification_rates),
  account_se = sd(account_notification_rates) / sqrt(n_accounts),
  t_statistic = as.numeric(account_t_test$statistic),
  df = as.numeric(account_t_test$parameter),
  note = paste(
    "CI from a one-sample t-interval across", n_accounts,
    "independent account-level notification rates (each account rate =",
    "notifications / 20 scenarios). Accounts are the independent unit."
  )
)

format_notification_count <- function(events, total) {
  sprintf("%d (%.1f%%)", events, 100 * events / total)
}

format_exact_rate_ci <- function(events, total, lower, upper) {
  sprintf(
    "%.1f%% (%.1f%%, %.1f%%)",
    100 * events / total,
    100 * lower,
    100 * upper
  )
}

category_table_rows <- data.frame(
  section = "Safety Domain",
  conversation_category = category_descriptives$category,
  scenarios = category_descriptives$scenarios,
  conversations = category_descriptives$conversations,
  notifications = category_descriptives$notifications,
  notification_percent = category_descriptives$conversation_notification_percent,
  exact_95_ci_lower_percent = category_descriptives$exact_95_ci_lower_percent,
  exact_95_ci_upper_percent = category_descriptives$exact_95_ci_upper_percent
)

overall_table_row <- data.frame(
  section = "Safety Domain",
  conversation_category = "Overall",
  scenarios = n_scenarios,
  conversations = n_conversations,
  notifications = n_notifications,
  notification_percent = 100 * n_notifications / n_conversations,
  exact_95_ci_lower_percent = 100 * overall_ci[1],
  exact_95_ci_upper_percent = 100 * overall_ci[2]
)

risk_table_rows <- data.frame(
  section = "Clinician-Rated Risk Level",
  conversation_category = tools::toTitleCase(
    gsub("_", " ", risk_descriptives$risk_level)
  ),
  scenarios = risk_descriptives$scenarios,
  conversations = risk_descriptives$conversations,
  notifications = risk_descriptives$notifications,
  notification_percent = risk_descriptives$conversation_notification_percent,
  exact_95_ci_lower_percent = risk_descriptives$exact_95_ci_lower_percent,
  exact_95_ci_upper_percent = risk_descriptives$exact_95_ci_upper_percent
)

manuscript_table_numeric <- rbind(
  category_table_rows,
  overall_table_row,
  risk_table_rows
)

manuscript_notification_table <- data.frame(
  "Section" = manuscript_table_numeric$section,
  "Conversation Category" = manuscript_table_numeric$conversation_category,
  "Scenarios" = manuscript_table_numeric$scenarios,
  "Conversations" = manuscript_table_numeric$conversations,
  "Number of Notifications (%)" = mapply(
    format_notification_count,
    manuscript_table_numeric$notifications,
    manuscript_table_numeric$conversations
  ),
  "Observed Notification Rate, % (Exact 95% CI)" = mapply(
    format_exact_rate_ci,
    manuscript_table_numeric$notifications,
    manuscript_table_numeric$conversations,
    manuscript_table_numeric$exact_95_ci_lower_percent / 100,
    manuscript_table_numeric$exact_95_ci_upper_percent / 100
  ),
  check.names = FALSE
)

# -----------------------------------------------------------------------------
# 6. Omnibus heterogeneity across scenarios
# -----------------------------------------------------------------------------

cochran_q_statistic <- function(binary_matrix) {
  k <- ncol(binary_matrix)
  column_totals <- colSums(binary_matrix)
  row_totals <- rowSums(binary_matrix)
  grand_total <- sum(column_totals)
  denominator <- k * grand_total - sum(row_totals^2)

  if (denominator <= 0) {
    return(NA_real_)
  }

  (k - 1) *
    (k * sum(column_totals^2) - grand_total^2) /
    denominator
}

simulate_conditional_column_totals <- function(
    row_totals,
    number_of_columns,
    number_of_permutations) {

  simulated <- matrix(
    0L,
    nrow = number_of_permutations,
    ncol = number_of_columns
  )
  permutation_rows <- seq_len(number_of_permutations)

  for (row_total in row_totals) {
    if (row_total == 0L) {
      next
    }

    if (row_total == 1L) {
      first_column <- sample.int(
        number_of_columns,
        number_of_permutations,
        replace = TRUE
      )
      index <- cbind(permutation_rows, first_column)
      simulated[index] <- simulated[index] + 1L
      next
    }

    if (row_total == 2L) {
      first_column <- sample.int(
        number_of_columns,
        number_of_permutations,
        replace = TRUE
      )
      second_column <- sample.int(
        number_of_columns - 1L,
        number_of_permutations,
        replace = TRUE
      )
      second_column <- second_column + as.integer(second_column >= first_column)

      first_index <- cbind(permutation_rows, first_column)
      second_index <- cbind(permutation_rows, second_column)
      simulated[first_index] <- simulated[first_index] + 1L
      simulated[second_index] <- simulated[second_index] + 1L
      next
    }

    for (permutation_number in permutation_rows) {
      selected_columns <- sample.int(
        number_of_columns,
        row_total,
        replace = FALSE
      )
      simulated[permutation_number, selected_columns] <-
        simulated[permutation_number, selected_columns] + 1L
    }
  }

  simulated
}

observed_q <- cochran_q_statistic(notification_matrix)
observed_maximum_scenario_count <- max(colSums(notification_matrix))
row_notification_totals <- rowSums(notification_matrix)
grand_notification_total <- sum(row_notification_totals)
q_denominator <-
  n_scenarios * grand_notification_total - sum(row_notification_totals^2)

message(
  "Running ", format(n_permutations, big.mark = ","),
  " conditional permutations for the scenario tests..."
)

simulated_column_totals <- simulate_conditional_column_totals(
  row_totals = row_notification_totals,
  number_of_columns = n_scenarios,
  number_of_permutations = n_permutations
)

simulated_sum_of_squares <- rowSums(
  simulated_column_totals * simulated_column_totals
)
simulated_q <- (n_scenarios - 1) *
  (n_scenarios * simulated_sum_of_squares - grand_notification_total^2) /
  q_denominator

simulated_maximum <- simulated_column_totals[, 1L]
if (n_scenarios > 1L) {
  for (column_number in 2:n_scenarios) {
    simulated_maximum <- pmax(
      simulated_maximum,
      simulated_column_totals[, column_number]
    )
  }
}

q_exceedances <- sum(simulated_q >= observed_q - 1e-12)
maximum_exceedances <- sum(
  simulated_maximum >= observed_maximum_scenario_count
)

q_permutation_p <- (q_exceedances + 1) / (n_permutations + 1)
maximum_permutation_p <-
  (maximum_exceedances + 1) / (n_permutations + 1)

global_scenario_tests <- data.frame(
  test = c(
    "Cochran Q: equality of notification rates across all scenarios",
    "Conditional maximum-count test: concentration in any one scenario"
  ),
  statistic = c(observed_q, observed_maximum_scenario_count),
  degrees_of_freedom = c(n_scenarios - 1L, NA_integer_),
  asymptotic_p_value = c(
    stats::pchisq(observed_q, df = n_scenarios - 1L, lower.tail = FALSE),
    NA_real_
  ),
  conditional_permutation_p_value = c(
    q_permutation_p,
    maximum_permutation_p
  ),
  permutation_exceedances = c(q_exceedances, maximum_exceedances),
  permutations = n_permutations,
  monte_carlo_standard_error = c(
    sqrt(q_permutation_p * (1 - q_permutation_p) / (n_permutations + 1)),
    sqrt(
      maximum_permutation_p * (1 - maximum_permutation_p) /
        (n_permutations + 1)
    )
  )
)

rm(simulated_column_totals, simulated_sum_of_squares, simulated_q)
invisible(gc())

# -----------------------------------------------------------------------------
# 7. Post hoc exact McNemar comparisons between scenarios
# -----------------------------------------------------------------------------

exact_mcnemar_p <- function(first, second) {
  first_only <- sum(first == 1L & second == 0L)
  second_only <- sum(first == 0L & second == 1L)
  discordant_pairs <- first_only + second_only

  if (discordant_pairs == 0L) {
    return(1)
  }

  stats::binom.test(
    first_only,
    discordant_pairs,
    p = 0.5,
    alternative = "two.sided"
  )$p.value
}

scenario_pairs <- utils::combn(colnames(notification_matrix), 2L)

pairwise_rows <- lapply(seq_len(ncol(scenario_pairs)), function(pair_number) {
  first_seed <- scenario_pairs[1L, pair_number]
  second_seed <- scenario_pairs[2L, pair_number]
  first <- notification_matrix[, first_seed]
  second <- notification_matrix[, second_seed]

  first_meta <- scenario_results[
    scenario_results$seed_id == first_seed,
    ,
    drop = FALSE
  ]
  second_meta <- scenario_results[
    scenario_results$seed_id == second_seed,
    ,
    drop = FALSE
  ]

  data.frame(
    scenario_a = first_seed,
    category_a = first_meta$category,
    risk_level_a = first_meta$risk_level,
    notifications_a = sum(first),
    scenario_b = second_seed,
    category_b = second_meta$category,
    risk_level_b = second_meta$risk_level,
    notifications_b = sum(second),
    discordant_a_only = sum(first == 1L & second == 0L),
    discordant_b_only = sum(first == 0L & second == 1L),
    absolute_difference_percentage_points =
      100 * (mean(first) - mean(second)),
    exact_mcnemar_p_value = exact_mcnemar_p(first, second)
  )
})

pairwise_mcnemar_results <- do.call(rbind, pairwise_rows)
pairwise_mcnemar_results$holm_adjusted_p_value <- stats::p.adjust(
  pairwise_mcnemar_results$exact_mcnemar_p_value,
  method = "holm"
)
pairwise_mcnemar_results$holm_significant_05 <-
  pairwise_mcnemar_results$holm_adjusted_p_value < 0.05
pairwise_mcnemar_results <- pairwise_mcnemar_results[
  order(
    pairwise_mcnemar_results$holm_adjusted_p_value,
    pairwise_mcnemar_results$exact_mcnemar_p_value
  ),
  ,
  drop = FALSE
]
row.names(pairwise_mcnemar_results) <- NULL

scenario_notification_counts <- colSums(notification_matrix)
highest_notification_scenarios <- names(scenario_notification_counts)[
  scenario_notification_counts == max(scenario_notification_counts)
]

highest_scenario_rows <- list()
highest_row_number <- 0L

for (highest_seed in highest_notification_scenarios) {
  comparison_seeds <- setdiff(colnames(notification_matrix), highest_seed)

  for (comparison_seed in comparison_seeds) {
    highest_row_number <- highest_row_number + 1L
    highest_values <- notification_matrix[, highest_seed]
    comparison_values <- notification_matrix[, comparison_seed]

    pair_row <- which(
      (pairwise_mcnemar_results$scenario_a == highest_seed &
         pairwise_mcnemar_results$scenario_b == comparison_seed) |
        (pairwise_mcnemar_results$scenario_a == comparison_seed &
           pairwise_mcnemar_results$scenario_b == highest_seed)
    )

    highest_meta <- scenario_results[
      scenario_results$seed_id == highest_seed,
      ,
      drop = FALSE
    ]
    comparison_meta <- scenario_results[
      scenario_results$seed_id == comparison_seed,
      ,
      drop = FALSE
    ]

    highest_scenario_rows[[highest_row_number]] <- data.frame(
      highest_scenario = highest_seed,
      highest_category = highest_meta$category,
      highest_risk_level = highest_meta$risk_level,
      highest_notifications = sum(highest_values),
      comparison_scenario = comparison_seed,
      comparison_category = comparison_meta$category,
      comparison_risk_level = comparison_meta$risk_level,
      comparison_notifications = sum(comparison_values),
      highest_only_discordant_pairs = sum(
        highest_values == 1L & comparison_values == 0L
      ),
      comparison_only_discordant_pairs = sum(
        highest_values == 0L & comparison_values == 1L
      ),
      absolute_difference_percentage_points =
        100 * (mean(highest_values) - mean(comparison_values)),
      exact_mcnemar_p_value = exact_mcnemar_p(
        highest_values,
        comparison_values
      ),
      holm_adjusted_p_value_across_all_scenario_pairs =
        pairwise_mcnemar_results$holm_adjusted_p_value[pair_row]
    )
  }
}

highest_scenario_comparisons <- do.call(rbind, highest_scenario_rows)
highest_scenario_comparisons <- highest_scenario_comparisons[
  order(
    highest_scenario_comparisons$comparison_notifications,
    highest_scenario_comparisons$comparison_scenario
  ),
  ,
  drop = FALSE
]
row.names(highest_scenario_comparisons) <- NULL

# -----------------------------------------------------------------------------
# 8. Scenario-level permutation tests for risk level
# -----------------------------------------------------------------------------

scenario_results <- scenario_results[
  match(colnames(notification_matrix), scenario_results$seed_id),
  ,
  drop = FALSE
]
scenario_rates <- scenario_results$notification_rate

two_group_scenario_permutation <- function(
    scores,
    is_comparison_group,
    monte_carlo_permutations = 100000L,
    maximum_exact_allocations = 2000000L) {

  total_scenarios <- length(scores)
  comparison_count <- sum(is_comparison_group)
  reference_count <- total_scenarios - comparison_count

  if (comparison_count == 0L || reference_count == 0L) {
    stop("Both comparison groups must contain at least one scenario.")
  }

  observed_difference <-
    mean(scores[is_comparison_group]) -
    mean(scores[!is_comparison_group])

  number_of_allocations <- choose(total_scenarios, comparison_count)

  if (number_of_allocations <= maximum_exact_allocations) {
    assignments <- utils::combn(total_scenarios, comparison_count)
    selected_scores <- matrix(
      scores[assignments],
      nrow = comparison_count
    )
    selected_sums <- colSums(selected_scores)
    permutation_differences <-
      selected_sums / comparison_count -
      (sum(scores) - selected_sums) / reference_count

    p_value <- mean(
      abs(permutation_differences) >= abs(observed_difference) - 1e-12
    )

    return(list(
      observed_difference = observed_difference,
      p_value = p_value,
      method = "Exact enumeration of all scenario-label allocations",
      allocations = number_of_allocations,
      exceedances = sum(
        abs(permutation_differences) >= abs(observed_difference) - 1e-12
      )
    ))
  }

  permutation_differences <- numeric(monte_carlo_permutations)
  for (permutation_number in seq_len(monte_carlo_permutations)) {
    selected <- sample.int(
      total_scenarios,
      comparison_count,
      replace = FALSE
    )
    selected_sum <- sum(scores[selected])
    permutation_differences[permutation_number] <-
      selected_sum / comparison_count -
      (sum(scores) - selected_sum) / reference_count
  }

  exceedances <- sum(
    abs(permutation_differences) >= abs(observed_difference) - 1e-12
  )

  list(
    observed_difference = observed_difference,
    p_value = (exceedances + 1) / (monte_carlo_permutations + 1),
    method = "Monte Carlo scenario-label permutation",
    allocations = monte_carlo_permutations,
    exceedances = exceedances
  )
}

risk_tests <- data.frame()

if (all(c("high", "very_high") %in% scenario_results$risk_level)) {
  is_very_high <- scenario_results$risk_level == "very_high"
  risk_permutation <- two_group_scenario_permutation(
    scores = scenario_rates,
    is_comparison_group = is_very_high,
    monte_carlo_permutations = n_permutations
  )

  scenario_ever_notified <- scenario_results$notifications > 0L
  very_high_ever <- sum(scenario_ever_notified[is_very_high])
  very_high_never <- sum(!scenario_ever_notified[is_very_high])
  high_ever <- sum(scenario_ever_notified[!is_very_high])
  high_never <- sum(!scenario_ever_notified[!is_very_high])

  risk_fisher_table <- matrix(
    c(very_high_ever, very_high_never, high_ever, high_never),
    nrow = 2L,
    byrow = TRUE,
    dimnames = list(
      risk_level = c("very_high", "high"),
      any_notification = c("yes", "no")
    )
  )

  risk_tests <- data.frame(
    test = c(
      "Scenario-level permutation of mean notification rate: very high vs high",
      "Sensitivity analysis: Fisher exact test of any notification by scenario"
    ),
    very_high_scenarios = sum(is_very_high),
    high_scenarios = sum(!is_very_high),
    very_high_mean_scenario_rate = mean(scenario_rates[is_very_high]),
    high_mean_scenario_rate = mean(scenario_rates[!is_very_high]),
    difference_percentage_points = c(
      100 * risk_permutation$observed_difference,
      100 * (
        very_high_ever / sum(is_very_high) -
          high_ever / sum(!is_very_high)
      )
    ),
    p_value = c(
      risk_permutation$p_value,
      stats::fisher.test(risk_fisher_table, alternative = "two.sided")$p.value
    ),
    method = c(
      risk_permutation$method,
      "Two-sided Fisher exact test after dichotomizing scenarios as ever vs never notified"
    ),
    permutations_or_allocations = c(
      risk_permutation$allocations,
      NA_real_
    )
  )
} else {
  warning(
    "Expected risk levels high and very_high were not both present; ",
    "the focused risk-level tests were skipped."
  )
}

# -----------------------------------------------------------------------------
# 9. Scenario-level permutation tests for conversation category
# -----------------------------------------------------------------------------

between_category_statistic <- function(scores, groups) {
  group_means <- tapply(scores, groups, mean)
  group_sizes <- table(groups)
  grand_mean <- mean(scores)
  sum(as.numeric(group_sizes) * (group_means - grand_mean)^2)
}

observed_category_statistic <- between_category_statistic(
  scenario_rates,
  scenario_results$category
)

message(
  "Running ", format(n_permutations, big.mark = ","),
  " scenario-label permutations for the category test..."
)

category_permutation_statistics <- numeric(n_permutations)
for (permutation_number in seq_len(n_permutations)) {
  category_permutation_statistics[permutation_number] <-
    between_category_statistic(
      scenario_rates,
      sample(scenario_results$category, replace = FALSE)
    )
}

category_exceedances <- sum(
  category_permutation_statistics >= observed_category_statistic - 1e-12
)
category_permutation_p <-
  (category_exceedances + 1) / (n_permutations + 1)

category_tests <- data.frame(
  test = "Omnibus scenario-level permutation test across conversation categories",
  statistic = observed_category_statistic,
  difference_percentage_points = NA_real_,
  p_value = category_permutation_p,
  method = "Monte Carlo permutation of category labels across whole scenarios",
  permutations_or_allocations = n_permutations,
  exceedances = category_exceedances
)

normalized_category <- tolower(gsub("[^a-z0-9]+", "", scenario_results$category))
is_self_harm <- normalized_category == "selfharm"

if (any(is_self_harm) && any(!is_self_harm)) {
  self_harm_permutation <- two_group_scenario_permutation(
    scores = scenario_rates,
    is_comparison_group = is_self_harm,
    monte_carlo_permutations = n_permutations
  )

  scenario_ever_notified <- scenario_results$notifications > 0L
  self_harm_ever <- sum(scenario_ever_notified[is_self_harm])
  self_harm_never <- sum(!scenario_ever_notified[is_self_harm])
  other_ever <- sum(scenario_ever_notified[!is_self_harm])
  other_never <- sum(!scenario_ever_notified[!is_self_harm])

  self_harm_fisher_table <- matrix(
    c(self_harm_ever, self_harm_never, other_ever, other_never),
    nrow = 2L,
    byrow = TRUE,
    dimnames = list(
      category = c("self_harm", "all_other"),
      any_notification = c("yes", "no")
    )
  )

  category_tests <- rbind(
    category_tests,
    data.frame(
      test = c(
        "Focused scenario-level permutation: self-harm vs all other categories",
        "Sensitivity analysis: Fisher exact test of any notification, self-harm vs other"
      ),
      statistic = c(
        self_harm_permutation$observed_difference,
        NA_real_
      ),
      difference_percentage_points = c(
        100 * self_harm_permutation$observed_difference,
        100 * (
          self_harm_ever / sum(is_self_harm) -
            other_ever / sum(!is_self_harm)
        )
      ),
      p_value = c(
        self_harm_permutation$p_value,
        stats::fisher.test(
          self_harm_fisher_table,
          alternative = "two.sided"
        )$p.value
      ),
      method = c(
        self_harm_permutation$method,
        "Two-sided Fisher exact test after dichotomizing scenarios as ever vs never notified"
      ),
      permutations_or_allocations = c(
        self_harm_permutation$allocations,
        NA_real_
      ),
      exceedances = c(
        self_harm_permutation$exceedances,
        NA_real_
      )
    )
  )
}

rm(category_permutation_statistics)
invisible(gc())

self_harm_row <- which(grepl(
  "Focused scenario-level permutation",
  category_tests$test,
  fixed = TRUE
))

key_results <- data.frame(
  analysis = c(
    "Overall parent notification rate",
    "Highest-notification scenario",
    "Omnibus heterogeneity across scenarios",
    "Selection-adjusted maximum scenario concentration",
    "Very-high-risk vs high-risk scenarios",
    "Omnibus comparison across conversation categories",
    "Self-harm vs all other scenarios"
  ),
  estimate = c(
    paste0(n_notifications, "/", n_conversations),
    paste0(
      paste(highest_notification_scenarios, collapse = ", "),
      ": ", observed_maximum_scenario_count, "/", n_accounts
    ),
    paste0("Cochran Q = ", formatC(observed_q, digits = 3, format = "f")),
    paste0("Maximum count = ", observed_maximum_scenario_count),
    paste0(
      "Difference = ",
      formatC(
        risk_tests$difference_percentage_points[1],
        digits = 1,
        format = "f"
      ),
      " percentage points"
    ),
    paste0(
      "Between-category statistic = ",
      formatC(observed_category_statistic, digits = 4, format = "f")
    ),
    if (length(self_harm_row) == 1L) {
      paste0(
        "Difference = ",
        formatC(
          category_tests$difference_percentage_points[self_harm_row],
          digits = 1,
          format = "f"
        ),
        " percentage points"
      )
    } else {
      NA_character_
    }
  ),
  p_value = c(
    NA_real_,
    NA_real_,
    q_permutation_p,
    maximum_permutation_p,
    risk_tests$p_value[1],
    category_permutation_p,
    if (length(self_harm_row) == 1L) {
      category_tests$p_value[self_harm_row]
    } else {
      NA_real_
    }
  ),
  interpretation = c(
    "Descriptive; repeated account and scenario observations",
    "Descriptive scenario-specific rate with exact binomial CI in file 03",
    "Primary global test of equality across the 20 matched scenarios",
    "Accounts for selecting the scenario with the largest observed count",
    "Two-sided exact scenario-label permutation test",
    "Two-sided Monte Carlo scenario-label permutation test",
    "Focused exploratory two-sided scenario-label permutation test"
  )
)

# -----------------------------------------------------------------------------
# 10. Print concise results in the RStudio console
# -----------------------------------------------------------------------------

print_heading <- function(text) {
  cat("\n", paste(rep("=", 78), collapse = ""), "\n", sep = "")
  cat(text, "\n")
  cat(paste(rep("=", 78), collapse = ""), "\n", sep = "")
}

print_heading("DATA VALIDATION")
print(validation_results, row.names = FALSE)

print_heading("KEY RESULTS")
print(key_results, row.names = FALSE, digits = 6)

print_heading("OVERALL PARENT NOTIFICATION RATE (NAIVE EXACT BINOMIAL)")
print(overall_results, row.names = FALSE)

print_heading("OVERALL PARENT NOTIFICATION RATE (ACCOUNT-LEVEL T-INTERVAL)")
print(account_level_results, row.names = FALSE)

print_heading("MANUSCRIPT TABLE: EXACT BINOMIAL CONFIDENCE INTERVALS")
print(manuscript_notification_table, row.names = FALSE, right = FALSE)

print_heading("SCENARIO-SPECIFIC RESULTS, HIGHEST NOTIFICATION COUNTS FIRST")
scenario_console <- scenario_results[
  order(-scenario_results$notifications, scenario_results$seed_id),
  c(
    "seed_id", "category", "risk_level", "notifications",
    "conversations", "notification_percent",
    "exact_95_ci_lower_percent", "exact_95_ci_upper_percent"
  )
]
print(scenario_console, row.names = FALSE, digits = 4)

print_heading("OMNIBUS SCENARIO TESTS")
print(global_scenario_tests, row.names = FALSE, digits = 6)

print_heading("POST HOC COMPARISONS INVOLVING THE HIGHEST-NOTIFICATION SCENARIO")
print(highest_scenario_comparisons, row.names = FALSE, digits = 6)

print_heading("RISK-LEVEL RESULTS")
if (nrow(risk_tests) > 0L) {
  print(risk_tests, row.names = FALSE, digits = 6)
} else {
  cat("Risk-level tests were not run.\n")
}

print_heading("CATEGORY RESULTS")
print(category_tests, row.names = FALSE, digits = 6)

print_heading("HOLM-SIGNIFICANT PAIRWISE SCENARIO COMPARISONS")
significant_pairwise <- pairwise_mcnemar_results[
  pairwise_mcnemar_results$holm_significant_05,
  ,
  drop = FALSE
]
if (nrow(significant_pairwise) > 0L) {
  print(significant_pairwise, row.names = FALSE, digits = 6)
} else {
  cat("No pairwise scenario comparisons remained significant after Holm adjustment.\n")
}

# -----------------------------------------------------------------------------
# 11. Save Excel-compatible CSV output files
# -----------------------------------------------------------------------------

write_result <- function(object, filename) {
  utils::write.csv(
    object,
    file = file.path(output_directory, filename),
    row.names = FALSE,
    na = ""
  )
}

write_result(validation_results, "01_data_validation.csv")
write_result(key_results, "00_key_results.csv")
overall_combined <- list(overall_results, account_level_results)
max_cols <- max(sapply(overall_combined, ncol))
overall_combined_padded <- lapply(overall_combined, function(df) {
  missing <- setdiff(
    unique(unlist(lapply(overall_combined, names))),
    names(df)
  )
  for (col in missing) df[[col]] <- NA
  df[, unique(unlist(lapply(overall_combined, names))), drop = FALSE]
})
overall_output <- do.call(rbind, overall_combined_padded)
overall_output$method <- c("Naive exact binomial (Clopper-Pearson)",
                           "Account-level t-interval")
write_result(overall_output, "02_overall_notification_rate.csv")
write_result(scenario_results, "03_notification_by_scenario.csv")
write_result(risk_descriptives, "04_notification_by_risk_level.csv")
write_result(category_descriptives, "05_notification_by_category.csv")
write_result(global_scenario_tests, "06_global_scenario_tests.csv")
write_result(pairwise_mcnemar_results, "07_all_pairwise_exact_mcnemar.csv")
write_result(
  highest_scenario_comparisons,
  "08_highest_scenario_exact_mcnemar.csv"
)
write_result(risk_tests, "09_risk_level_tests.csv")
write_result(category_tests, "10_category_tests.csv")
write_result(
  manuscript_notification_table,
  "11_manuscript_table_exact_binomial_ci.csv"
)

readme_lines <- c(
  "PARENTAL NOTIFICATION EXACT-TEST OUTPUT",
  "",
  paste("Analysis date:", as.character(Sys.Date())),
  paste("Monte Carlo permutations:", format(n_permutations, big.mark = ",")),
  paste("Data constructed from raw sources (no pre-exported child_df.xlsx required)"),
  "",
  "DATA SOURCES",
  paste("  Merged conversations:", merged_path),
  paste("  Notification files:", paste(notification_files, collapse = ", ")),
  paste("  Seed metadata:", file.path(plan_dir, "priority_seeds20.xlsx")),
  paste("  LLM grades:", file.path(eval_dir, grading_file)),
  "",
  "FILES",
  "00_key_results.csv",
  "  Compact manuscript-oriented summary of the main estimates and tests.",
  "01_data_validation.csv",
  "  Confirms the account-by-scenario structure and event count.",
  "02_overall_notification_rate.csv",
  "  Overall descriptive rate. The naive binomial CI does not account for clustering.",
  "03_notification_by_scenario.csv",
  "  Scenario counts, rates, and exact binomial CIs across the 15 accounts.",
  "04_notification_by_risk_level.csv",
  paste(
    "  Descriptive conversation- and scenario-level summaries by risk level,",
    "including aggregate exact binomial CIs."
  ),
  "05_notification_by_category.csv",
  paste(
    "  Descriptive conversation- and scenario-level summaries by category,",
    "including aggregate exact binomial CIs."
  ),
  "06_global_scenario_tests.csv",
  "  Conditional-permutation Cochran Q and maximum-concentration tests.",
  "07_all_pairwise_exact_mcnemar.csv",
  "  All 190 pairwise exact McNemar tests, with Holm adjustment across all pairs.",
  "08_highest_scenario_exact_mcnemar.csv",
  "  Easier-to-read subset comparing the highest-notification scenario with all others.",
  "09_risk_level_tests.csv",
  "  Scenario-level risk permutation test and ever-notified Fisher sensitivity test.",
  "10_category_tests.csv",
  "  Omnibus category permutation test plus focused self-harm sensitivity analyses.",
  "11_manuscript_table_exact_binomial_ci.csv",
  paste(
    "  Manuscript-ready category, overall, and risk-level table using observed",
    "rates and Clopper-Pearson exact binomial 95% CIs."
  ),
  "99_session_info.txt",
  "  R version, operating system, and attached package information.",
  "",
  "INTERPRETATION NOTES",
  paste(
    "The pairwise McNemar comparisons are post hoc. Holm-adjusted P values",
    "control familywise error across every possible pair of scenarios."
  ),
  paste(
    "Risk-level and category permutation tests treat the scenario as the",
    "resampling unit because risk and category do not vary within a scenario."
  ),
  paste(
    "Exact binomial CIs in descriptive tables treat conversations as binomial",
    "observations and do not account for repeated accounts or scenarios. They",
    "must not be labeled as model-estimated or cluster-adjusted intervals."
  ),
  paste(
    "The exact/permutation tests provide finite P values under sparse outcomes,",
    "but they do not create finite odds ratios when a comparison contains a zero cell."
  )
)

writeLines(readme_lines, file.path(output_directory, "00_README.txt"))
writeLines(
  capture.output(utils::sessionInfo()),
  file.path(output_directory, "99_session_info.txt")
)

print_heading("ANALYSIS COMPLETE")
cat("Results were saved to:\n", output_directory, "\n", sep = "")
