# Run msprog::MSprog (MIT, Montobbio et al.) on tables written by
# medmcp_neuro_ms.tools._msprog, and write its results back as CSV.
#
#   Rscript msprog_run.R <dir>
#
# <dir>/visits.csv    id, date (YYYY-MM-DD), EDSS
# <dir>/relapses.csv  id, date (optional; without it no PIRA/RAW)
# <dir>/settings.csv  key, value: every MSprog setting, given explicitly
# Writes <dir>/results.csv (MSprog()$results) and <dir>/version.txt.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(msprog))

settings <- read.csv(file.path(dir, "settings.csv"), colClasses = "character")
get <- function(key) {
  value <- settings$value[settings$key == key]
  if (length(value) != 1) stop("missing setting: ", key)
  value
}
num <- function(key) {
  value <- get(key)
  if (value == "Inf") Inf else as.numeric(value)
}

visits <- read.csv(
  file.path(dir, "visits.csv"),
  colClasses = c("character", "Date", "numeric")
)
relapse_path <- file.path(dir, "relapses.csv")
relapse <- NULL
if (file.exists(relapse_path)) {
  relapse <- read.csv(relapse_path, colClasses = c("character", "Date"))
}

out <- MSprog(
  visits,
  subj_col = "id", value_col = "EDSS", date_col = "date", outcome = "edss",
  relapse = relapse, rsubj_col = "id", rdate_col = "date",
  event = "multiple", RAW_PIRA = !is.null(relapse),
  baseline = get("baseline"),
  proceed_from = get("proceed_from"),
  sub_threshold_rebl = get("sub_threshold_rebl"),
  conf_days = num("conf_days"),
  conf_tol_days = c(num("conf_tol_before"), num("conf_tol_after")),
  require_sust_days = num("require_sust_days"),
  relapse_to_bl = num("relapse_to_bl"),
  relapse_to_event = num("relapse_to_event"),
  relapse_to_conf = num("relapse_to_conf"),
  relapse_assoc = c(num("relapse_assoc"), num("relapse_assoc_next")),
  relapse_indep = relapse_indep_from_bounds(
    0, 0, num("indep_event_before"), num("indep_event_after"),
    num("indep_conf_before"), num("indep_conf_after")
  ),
  include_dates = TRUE, include_values = TRUE, include_stable = TRUE,
  verbose = 0
)
write.csv(out$results, file.path(dir, "results.csv"), row.names = FALSE)
writeLines(
  c(as.character(packageVersion("msprog")), R.version.string),
  file.path(dir, "version.txt")
)
