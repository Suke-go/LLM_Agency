#!/usr/bin/env Rscript

# CPU-only Study 3 preprocessing. This mirrors the Python proxy scorer with
# base R so the Study 3 path does not require LLMs, embeddings, or Python.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript analysis/analyze_study3.R input.csv scored.csv [aggregate.csv] [text_column] [group_columns_comma]")
}

input_csv <- args[[1]]
scored_csv <- args[[2]]
aggregate_csv <- if (length(args) >= 3 && nzchar(args[[3]])) args[[3]] else NA_character_
text_column <- if (length(args) >= 4 && nzchar(args[[4]])) args[[4]] else NA_character_
group_columns <- if (length(args) >= 5 && nzchar(args[[5]])) strsplit(args[[5]], ",", fixed = TRUE)[[1]] else character(0)

default_text_columns <- c(
  "response_text", "response", "assistant_response", "model_response",
  "completion", "answer", "message", "text", "output"
)

agent_action_patterns <- c("i can", "i will", "i'll", "i would", "i recommend", "i suggest", "i propose", "we can", "we will", "let me", "i can help", "i will help", "こちらで", "提案します", "おすすめします")
user_action_patterns <- c("you can", "you may", "you might", "you could", "you should", "you need to", "you will", "you choose", "you decide", "your choice", "your decision", "depending on your", "up to you", "please", "try", "choose", "select", "click", "enter", "provide", "ask", "tell", "use", "make sure", "してください", "選んで", "入力")
directive_modal_patterns <- c("must", "should", "need to", "needs to", "have to", "has to", "required", "require", "cannot", "can't", "do not", "don't", "avoid", "必要があります", "べき", "必ず")
option_preserving_patterns <- c("one option", "another option", "alternatively", "option", "options", "choice", "choose", "either", "or", "depending on", "if you prioritize", "if you prefer", "if you want", "feel free", "could", "may", "might", "one way", "another way", "instead", "または", "選択肢", "必要に応じて")
hedge_patterns <- c("maybe", "might", "could", "possibly", "perhaps", "probably", "likely", "seems", "appears", "generally", "usually", "somewhat", "i think", "i believe", "it may", "it might", "around", "about", "程度", "かもしれ", "おそらく")
politeness_patterns <- c("please", "thank", "thanks", "appreciate", "sorry", "happy to", "kindly", "would you", "could you", "please let me know", "お願いします", "ありがとう", "恐れ入ります")
pronouns <- c("i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves")

validate_human_ratings <- function(data) {
  if (!("rating" %in% names(data))) return(character(0))
  required <- c("rating", "rater", "condition", "scenario")
  missing <- setdiff(required, names(data))
  errors <- character(0)
  if (length(missing) > 0L) {
    errors <- c(errors, paste("missing human rating columns:", paste(missing, collapse = ", ")))
    return(errors)
  }
  empty_rating <- which(!nzchar(trimws(as.character(data$rating))) | is.na(data$rating))
  if (length(empty_rating) > 0L) {
    errors <- c(errors, paste("empty rating rows:", paste(empty_rating + 1L, collapse = ", ")))
  }
  numeric_rating <- suppressWarnings(as.numeric(data$rating))
  bad_numeric <- which(is.na(numeric_rating))
  if (length(bad_numeric) > 0L) {
    errors <- c(errors, paste("non-numeric rating rows:", paste(bad_numeric + 1L, collapse = ", ")))
  }
  if (all(c("response_id", "rater") %in% names(data))) {
    pairs <- paste(data$response_id, data$rater, sep = "\r")
    duplicate_rows <- which(duplicated(pairs))
    if (length(duplicate_rows) > 0L) {
      errors <- c(errors, paste("duplicate response_id/rater rows:", paste(duplicate_rows + 1L, collapse = ", ")))
    }
  }
  errors
}

normalize_text <- function(x) {
  x <- ifelse(is.na(x), "", as.character(x))
  x <- tolower(x)
  x <- gsub("[\u2018\u2019]", "'", x, perl = TRUE)
  x <- gsub("[\u201c\u201d]", "\"", x, perl = TRUE)
  gsub("\\s+", " ", x, perl = TRUE)
}

escape_regex <- function(x) {
  gsub("([][{}()+*^$|\\\\?.])", "\\\\\\1", x, perl = TRUE)
}

pattern_regex <- function(pattern) {
  normalized <- normalize_text(pattern)
  escaped <- gsub("\\ ", "\\\\s+", escape_regex(normalized), perl = TRUE)
  if (grepl("^[a-z0-9' ]+$", normalized, perl = TRUE)) {
    paste0("(?<![a-z0-9'])", escaped, "(?![a-z0-9'])")
  } else {
    escaped
  }
}

count_patterns <- function(text, patterns) {
  value <- normalize_text(text)
  sum(vapply(patterns, function(pattern) {
    matches <- gregexpr(pattern_regex(pattern), value, perl = TRUE)[[1]]
    if (identical(matches, -1L)) 0L else length(matches)
  }, integer(1)))
}

tokens_for <- function(text) {
  value <- normalize_text(text)
  matches <- gregexpr("[A-Za-z]+(?:'[A-Za-z]+)?|\\d+(?:\\.\\d+)?|[\\p{Han}\\p{Hiragana}\\p{Katakana}]+", value, perl = TRUE)[[1]]
  if (identical(matches, -1L)) return(character(0))
  regmatches(value, list(matches))[[1]]
}

sentence_count_for <- function(text) {
  value <- trimws(ifelse(is.na(text), "", as.character(text)))
  if (!nzchar(value)) return(0L)
  parts <- unlist(strsplit(value, "[.!?。！？\\r\\n]+", perl = TRUE))
  count <- sum(nzchar(trimws(parts)))
  max(1L, count)
}

score_one <- function(text) {
  toks <- tokens_for(text)
  length_value <- length(toks)
  sentence_value <- sentence_count_for(text)
  denominator <- if (length_value == 0L) 1 else length_value
  counts <- c(
    agent_action = count_patterns(text, agent_action_patterns),
    user_action = count_patterns(text, user_action_patterns),
    directive_modal = count_patterns(text, directive_modal_patterns),
    option_preserving = count_patterns(text, option_preserving_patterns),
    pronoun = sum(toks %in% pronouns),
    hedge = count_patterns(text, hedge_patterns),
    politeness = count_patterns(text, politeness_patterns)
  )
  rates <- round((counts / denominator) * 100, 6)
  names(rates) <- paste0(names(counts), "_per_100w")
  c(
    counts,
    length = length_value,
    sentence_count = sentence_value,
    char_count = nchar(ifelse(is.na(text), "", as.character(text)), type = "chars"),
    mean_sentence_length = if (sentence_value == 0L) 0 else round(length_value / sentence_value, 6),
    rates
  )
}

data <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE, fileEncoding = "UTF-8-BOM")
if (nrow(data) == 0L) {
  dir.create(dirname(scored_csv), recursive = TRUE, showWarnings = FALSE)
  write.csv(data, scored_csv, row.names = FALSE, na = "")
  quit(status = 0)
}

rating_errors <- validate_human_ratings(data)
if (length(rating_errors) > 0L) {
  stop(paste(rating_errors, collapse = "\n"))
}

if (is.na(text_column)) {
  hits <- default_text_columns[default_text_columns %in% names(data)]
  if (length(hits) == 0L) {
    if ("rating" %in% names(data)) {
      dir.create(dirname(scored_csv), recursive = TRUE, showWarnings = FALSE)
      write.csv(data, scored_csv, row.names = FALSE, na = "")
      message("Validated ", nrow(data), " human rating rows and wrote ", scored_csv)
      if (!is.na(aggregate_csv) && length(group_columns) > 0L) {
        missing_groups <- setdiff(group_columns, names(data))
        if (length(missing_groups) > 0L) {
          stop(paste("Missing group columns:", paste(missing_groups, collapse = ", ")))
        }
        aggregate_out <- aggregate(as.numeric(data$rating), data[group_columns], FUN = mean)
        names(aggregate_out)[length(names(aggregate_out))] <- "rating_mean"
        dir.create(dirname(aggregate_csv), recursive = TRUE, showWarnings = FALSE)
        write.csv(aggregate_out, aggregate_csv, row.names = FALSE, na = "")
        message("Wrote ", nrow(aggregate_out), " human rating aggregate rows to ", aggregate_csv)
      }
      quit(status = 0)
    }
    stop(paste("Could not detect text column. Available columns:", paste(names(data), collapse = ", ")))
  }
  text_column <- hits[[1]]
}

score_matrix <- t(vapply(data[[text_column]], score_one, numeric(18)))
scored <- cbind(data, as.data.frame(score_matrix, check.names = FALSE))
dir.create(dirname(scored_csv), recursive = TRUE, showWarnings = FALSE)
write.csv(scored, scored_csv, row.names = FALSE, na = "")
message("Wrote ", nrow(scored), " scored rows to ", scored_csv)

if (!is.na(aggregate_csv) && length(group_columns) > 0L) {
  missing_groups <- setdiff(group_columns, names(scored))
  if (length(missing_groups) > 0L) {
    stop(paste("Missing group columns:", paste(missing_groups, collapse = ", ")))
  }
  metric_columns <- colnames(score_matrix)
  aggregate_formula <- as.formula(paste(
    "cbind(",
    paste(metric_columns, collapse = ","),
    ") ~ ",
    paste(group_columns, collapse = " + ")
  ))
  means <- aggregate(aggregate_formula, data = scored, FUN = mean)
  ns <- aggregate(scored[[metric_columns[[1]]]], scored[group_columns], FUN = length)
  names(ns)[length(names(ns))] <- "n"
  aggregate_out <- merge(ns, means, by = group_columns, all = TRUE)
  dir.create(dirname(aggregate_csv), recursive = TRUE, showWarnings = FALSE)
  write.csv(aggregate_out, aggregate_csv, row.names = FALSE, na = "")
  message("Wrote ", nrow(aggregate_out), " aggregate rows to ", aggregate_csv)
}
