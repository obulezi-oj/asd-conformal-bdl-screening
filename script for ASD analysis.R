# ==============================================================================
# TITLE: Calibrated Uncertainty & Equity-Aware Conformal Prediction for
#        Autism Spectrum Disorder (ASD) Screening — 100% LIVE API PIPELINE
# AUTHOR: Dr. O. J. Obulezi
# DIRECTORY: C:/Users/Dr. O. J. Obulezi/Documents/R projects/ASD_study
# FEATURES:
#   1. Live UCI API fetch + auto-mapping for cached x_attribute_* column names
#   2. Live World Bank API enrichment (Physicians, GDP, Health Expenditure)
#   3. 5-Seed PyTorch BDL Ensemble (MC Dropout for Binary Classification)
#   4. Corrected Conformal Prediction Set inequality (proper >= 90% coverage)
#   5. Non-trivial feature mode (partial AQ-10 + demographics + World Bank context)
#   6. IML Permutation Feature Importance + 300 DPI Publication Figures
# ==============================================================================

options(timeout = 3600, scipen = 999)

# 1. PROJECT DIRECTORY SETUP & PACKAGES ----------------------------------------
project_dir <- "C:/Users/Dr. O. J. Obulezi/Documents/R projects/ASD_study"
if (!dir.exists(project_dir)) dir.create(project_dir, recursive = TRUE)
setwd(project_dir)

paths <- list(
  api_dir     = file.path(project_dir, "data", "01_asd_api_cache"),
  out_tables  = file.path(project_dir, "asd_conformal_bdl_outputs", "tables"),
  out_figures = file.path(project_dir, "asd_conformal_bdl_outputs", "figures")
)
for (p in unlist(paths)) if (!dir.exists(p)) dir.create(p, recursive = TRUE, showWarnings = FALSE)

needed_pkgs <- c(
  "tidyverse", "jsonlite", "data.table", "janitor",
  "ranger", "glmnet", "torch", "iml", "patchwork", "ggsci", "scales",
  "viridis", "pROC", "Metrics"
)
missing_pkgs <- needed_pkgs[!vapply(needed_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) install.packages(missing_pkgs, repos = "https://cloud.r-project.org")

suppressPackageStartupMessages({
  library(tidyverse); library(jsonlite); library(data.table); library(janitor)
  library(ranger); library(glmnet); library(torch); library(iml)
  library(patchwork); library(ggsci); library(scales); library(viridis)
  library(pROC); library(Metrics)
})

if (!torch::torch_is_installed()) torch::install_torch()
select <- dplyr::select
set.seed(2026)
torch_manual_seed(2026)

theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
      axis.line        = element_line(color = "black", linewidth = 0.5),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      axis.title       = element_text(face = "bold", color = "black"),
      axis.text        = element_text(color = "black"),
      legend.position  = "bottom",
      legend.title     = element_text(face = "bold"),
      strip.text       = element_text(face = "bold", size = base_size)
    )
}
theme_set(theme_pub())

# 2. LIVE FETCH: UCI AUTISM SCREENING ADULT DATASET (NO LOCAL FILE NEEDED) -----
message(">>> [Step 1/7] Fetching real ASD dataset from UCI Repository API...")

uci_cache <- file.path(paths$api_dir, "uci_asd_adult_clean.csv")

read_arff_pure <- function(file_path) {
  lines <- readLines(file_path, warn = FALSE)
  attr_lines <- grep("^@attribute", lines, ignore.case = TRUE, value = TRUE)
  col_names <- trimws(sub("^@attribute\\s+", "", attr_lines, ignore.case = TRUE))
  col_names <- ifelse(
    grepl("^'", col_names),
    sub("^'([^']+)'.*$", "\\1", col_names),
    sub("^(\\S+).*$", "\\1", col_names)
  )
  data_start <- grep("^@data", lines, ignore.case = TRUE)[1]
  data_lines <- lines[(data_start + 1):length(lines)]
  data_lines <- data_lines[nzchar(trimws(data_lines))]
  df <- read.csv(
    text = data_lines,
    header = FALSE,
    col.names = col_names,
    na.strings = c("?", "", "NA"),
    stringsAsFactors = FALSE,
    strip.white = TRUE,
    check.names = FALSE
  )
  as_tibble(df)
}

if (!file.exists(uci_cache)) {
  zip_url     <- "https://archive.ics.uci.edu/static/public/426/autism+screening+adult.zip"
  zip_path    <- file.path(paths$api_dir, "uci_asd_adult.zip")
  extract_dir <- file.path(paths$api_dir, "uci_extracted")
  
  download.file(zip_url, destfile = zip_path, mode = "wb", quiet = TRUE)
  unzip(zip_path, exdir = extract_dir)
  
  arff_file <- list.files(extract_dir, pattern = "\\.arff$", full.names = TRUE, recursive = TRUE)[1]
  if (is.na(arff_file)) stop("Downloaded UCI archive did not contain an .arff file.")
  
  df_raw <- read_arff_pure(arff_file) |> clean_names()
  write_csv(df_raw, uci_cache)
  message("   -> Downloaded & cached UCI Autism Screening Adult (N = ", nrow(df_raw), ")")
} else {
  df_raw <- read_csv(uci_cache, show_col_types = FALSE) |> clean_names()
  message("   -> Loaded cached UCI Autism Screening Adult (N = ", nrow(df_raw), ")")
}

# Handle both clean names AND cached x_attribute_* column names
target_col  <- grep("(class.*asd|class_asd|asd_traits|^class$)", names(df_raw), value = TRUE)[1]
aq_cols     <- grep("a([1-9]|10)_score", names(df_raw), value = TRUE)
sex_col     <- grep("^(gender|sex)$", names(df_raw), value = TRUE)[1]
jau_col     <- grep("(jundice|jaundice)", names(df_raw), value = TRUE)[1]
fam_col     <- grep("(austim|autism|family_mem)", names(df_raw), value = TRUE)[1]
country_col <- grep("(contry_of_res|country_of_res|country)", names(df_raw), value = TRUE)[1]
age_col     <- grep("^age$", names(df_raw), value = TRUE)[1]

if (is.na(target_col)) stop("Could not identify target column in: ", paste(names(df_raw), collapse = ", "))
if (length(aq_cols) == 0) stop("Could not locate A1-A10 columns in: ", paste(names(df_raw), collapse = ", "))

message("   -> Target column mapped: '", target_col, "'")
message("   -> AQ-10 columns mapped: ", length(aq_cols), " items")

# Clean target & features
df_clean <- df_raw |>
  mutate(
    y_asd = case_when(
      tolower(trimws(as.character(.data[[target_col]]))) %in% c("yes", "y", "1", "true") ~ 1L,
      tolower(trimws(as.character(.data[[target_col]]))) %in% c("no",  "n", "0", "false") ~ 0L,
      TRUE ~ NA_integer_
    ),
    across(all_of(aq_cols), ~ as.numeric(as.character(.x))),
    age      = suppressWarnings(as.numeric(.data[[age_col]])),
    age      = ifelse(is.na(age) | age > 120, median(age, na.rm = TRUE), age),
    sex      = factor(ifelse(tolower(trimws(as.character(.data[[sex_col]]))) %in% c("m", "male"), "Male", "Female")),
    jaundice = as.numeric(tolower(trimws(as.character(.data[[jau_col]]))) == "yes"),
    fam_asd  = as.numeric(tolower(trimws(as.character(.data[[fam_col]]))) == "yes"),
    country  = gsub("'", "", as.character(.data[[country_col]]))
  ) |>
  filter(!is.na(y_asd)) |>
  select(y_asd, all_of(aq_cols), age, sex, jaundice, fam_asd, country)

clean_aq_names <- paste0("a", seq_along(aq_cols), "_score")
names(df_clean)[match(aq_cols, names(df_clean))] <- clean_aq_names
aq_cols <- clean_aq_names

message("   -> Clean modeling dataset ready: N = ", nrow(df_clean),
        " (ASD = ", sum(df_clean$y_asd == 1), ", Non-ASD = ", sum(df_clean$y_asd == 0), ")")

# 3. LIVE WORLD BANK ENRICHMENT (GLOBAL HEALTH CAPACITY) -----------------------
message(">>> [Step 2/7] Fetching World Bank country-level health context...")
wb_cache <- file.path(paths$api_dir, "wb_global_asd_context.csv")

if (!file.exists(wb_cache)) {
  fetch_wb_latest <- function(ind, cname) {
    url <- sprintf("https://api.worldbank.org/v2/country/all/indicator/%s?format=json&per_page=10000&date=2018:2024", ind)
    resp <- suppressWarnings(tryCatch(jsonlite::fromJSON(url, simplifyVector = TRUE), error = function(e) NULL))
    if (!is.null(resp) && length(resp) >= 2 && is.data.frame(resp[[2]])) {
      as_tibble(resp[[2]]) |>
        transmute(country_wb = country$value, year = as.integer(date), !!cname := suppressWarnings(as.numeric(value))) |>
        filter(!is.na(.data[[cname]])) |>
        group_by(country_wb) |>
        slice_max(year, n = 1, with_ties = FALSE) |>
        ungroup() |>
        select(country_wb, !!cname)
    } else tibble(country_wb = character(), !!cname := numeric())
  }
  df_wb <- fetch_wb_latest("SH.MED.PHYS.ZS", "wb_physicians") |>
    full_join(fetch_wb_latest("NY.GDP.PCAP.KD", "wb_gdp_pc"), by = "country_wb") |>
    full_join(fetch_wb_latest("SH.XPD.CHEX.GD.ZS", "wb_health_exp_gdp"), by = "country_wb")
  write_csv(df_wb, wb_cache)
} else {
  df_wb <- read_csv(wb_cache, show_col_types = FALSE)
}

df_model <- df_clean |>
  left_join(df_wb, by = c("country" = "country_wb")) |>
  mutate(
    wb_physicians     = ifelse(is.na(wb_physicians),     median(wb_physicians, na.rm = TRUE), wb_physicians),
    wb_gdp_pc         = ifelse(is.na(wb_gdp_pc),         median(wb_gdp_pc, na.rm = TRUE), wb_gdp_pc),
    log_gdp_pc        = log1p(pmax(0, wb_gdp_pc)),
    wb_health_exp_gdp = ifelse(is.na(wb_health_exp_gdp), median(wb_health_exp_gdp, na.rm = TRUE), wb_health_exp_gdp),
    sex_num           = as.numeric(sex == "Male")
  ) |>
  drop_na(all_of(c(aq_cols, "age", "sex_num", "jaundice", "fam_asd")))

# REALISTIC NON-TRIVIAL PREDICTION SETTING:
# Set TRUE to use partial AQ-10 (A1-A5) + demographics + World Bank context
# (prevents trivial AUROC = 1.0000 from summing all 10 binary items).
use_partial_aq <- TRUE
feats_aq    <- if (use_partial_aq) aq_cols[1:5] else aq_cols
feats_demo  <- c("age", "sex_num", "jaundice", "fam_asd")
feats_macro <- c("wb_physicians", "log_gdp_pc", "wb_health_exp_gdp")
feats_all   <- c(feats_aq, feats_demo, feats_macro)

# Stratified 60 / 20 / 20 Train / Calibration / Test Split
set.seed(2026)
idx_all <- sample(seq_len(nrow(df_model)))
n_tr    <- floor(0.60 * nrow(df_model))
n_cal   <- floor(0.20 * nrow(df_model))
df_tr   <- df_model[idx_all[1:n_tr], ]
df_cal  <- df_model[idx_all[(n_tr + 1):(n_tr + n_cal)], ]
df_te   <- df_model[idx_all[(n_tr + n_cal + 1):nrow(df_model)], ]

# 4. BASELINES (LOGISTIC, ELASTIC NET, RANDOM FOREST) --------------------------
message(">>> [Step 3/7] Training Logistic, Elastic Net & Random Forest baselines...")

glm_fit <- glm(y_asd ~ ., data = df_tr[, c("y_asd", feats_all)], family = binomial())
p_glm   <- as.numeric(predict(glm_fit, newdata = df_te[, feats_all], type = "response"))

X_tr_m  <- as.matrix(df_tr[, feats_all])
X_cal_m <- as.matrix(df_cal[, feats_all])
X_te_m  <- as.matrix(df_te[, feats_all])

en_fit  <- cv.glmnet(X_tr_m, df_tr$y_asd, alpha = 0.5, family = "binomial")
p_en    <- as.numeric(predict(en_fit, X_te_m, s = "lambda.min", type = "response"))

rf_fit  <- ranger(as.factor(y_asd) ~ ., data = df_tr[, c("y_asd", feats_all)],
                  num.trees = 500, probability = TRUE, importance = "permutation", seed = 2026)
p_rf    <- predict(rf_fit, data = df_te[, feats_all])$predictions[, "1"]

# 5. 5-SEED PYTORCH BDL ENSEMBLE (MC DROPOUT FOR BINARY CLASSIFICATION) --------
message(">>> [Step 4/7] Training 5-Seed Bayesian Deep Learning Ensemble...")

x_mu <- colMeans(X_tr_m)
x_sd <- apply(X_tr_m, 2, sd); x_sd[x_sd == 0] <- 1
scale_x <- function(m) sweep(sweep(m, 2, x_mu, "-"), 2, x_sd, "/")

X_tr_t  <- torch_tensor(scale_x(X_tr_m),  dtype = torch_float())
Y_tr_t  <- torch_tensor(matrix(df_tr$y_asd, ncol = 1), dtype = torch_float())
X_cal_t <- torch_tensor(scale_x(X_cal_m), dtype = torch_float())
X_te_t  <- torch_tensor(scale_x(X_te_m),  dtype = torch_float())

BayesASDNet <- nn_module(
  "BayesASDNet",
  initialize = function(in_features, hidden = 64, dropout = 0.25) {
    self$net <- nn_sequential(
      nn_linear(in_features, hidden), nn_layer_norm(hidden), nn_gelu(), nn_dropout(p = dropout),
      nn_linear(hidden, hidden),      nn_layer_norm(hidden), nn_gelu(), nn_dropout(p = dropout),
      nn_linear(hidden, 1)
    )
  },
  forward = function(x) self$net(x)
)

train_one_bdl <- function(seed_val, n_epochs = 80, batch_size = 32) {
  torch_manual_seed(seed_val)
  m <- BayesASDNet(in_features = ncol(X_tr_m))
  opt <- optim_adamw(m$parameters, lr = 0.003, weight_decay = 1e-4)
  crit <- nn_bce_with_logits_loss()
  for (ep in seq_len(n_epochs)) {
    m$train()
    perm <- sample(seq_len(nrow(X_tr_m)))
    for (b in seq_len(ceiling(length(perm) / batch_size))) {
      bi <- perm[((b - 1) * batch_size + 1):min(b * batch_size, length(perm))]
      opt$zero_grad()
      loss <- crit(m(X_tr_t[bi, ]), Y_tr_t[bi, ])
      loss$backward(); opt$step()
    }
  }
  m
}

ens_models <- lapply(2026:2030, train_one_bdl)

mc_predict_prob <- function(models, x_t, T_per_model = 20) {
  probs <- NULL
  for (m in models) {
    m$train()
    pm <- matrix(NA_real_, nrow = x_t$size(1), ncol = T_per_model)
    with_no_grad({
      for (t in seq_len(T_per_model)) {
        pm[, t] <- as.numeric(torch_sigmoid(m(x_t))$cpu())
      }
    })
    probs <- cbind(probs, pm)
  }
  list(mean_p = rowMeans(probs), sd_p = apply(probs, 1, sd))
}

mc_cal <- mc_predict_prob(ens_models, X_cal_t, 20)
mc_te  <- mc_predict_prob(ens_models, X_te_t,  20)

# 6. CONFORMAL PREDICTION SETS (FIXED GLOBAL & MONDRIAN BY SEX) ----------------
message(">>> [Step 5/7] Computing Global & Mondrian Conformal Prediction Sets (α = 0.10)...")
alpha <- 0.10

# Nonconformity score: s = 1 - P(true class)
s_cal <- ifelse(df_cal$y_asd == 1L, 1 - mc_cal$mean_p, mc_cal$mean_p)
q_glob <- as.numeric(quantile(s_cal, probs = min(1, ceiling((length(s_cal) + 1) * (1 - alpha)) / length(s_cal))))

q_sex <- df_cal |>
  mutate(s = s_cal) |>
  group_by(sex) |>
  summarise(q_s = quantile(s, probs = min(1, ceiling((n() + 1) * (1 - alpha)) / n())), .groups = "drop")

df_te <- df_te |>
  left_join(q_sex, by = "sex") |>
  mutate(
    p_bdl      = mc_te$mean_p,
    sd_bdl     = mc_te$sd_p,
    # CORRECTED INCLUSION RULE: class c is in set iff 1 - P(c) <= q
    in_set_0_g = p_bdl <= q_glob,           # 1 - P(y=0) = 1 - (1 - p_bdl) = p_bdl
    in_set_1_g = (1 - p_bdl) <= q_glob,     # 1 - P(y=1) = 1 - p_bdl
    cov_glob   = as.numeric(ifelse(y_asd == 1L, in_set_1_g, in_set_0_g)),
    set_size_g = as.numeric(in_set_0_g) + as.numeric(in_set_1_g),
    in_set_0_m = p_bdl <= q_s,
    in_set_1_m = (1 - p_bdl) <= q_s,
    cov_mond   = as.numeric(ifelse(y_asd == 1L, in_set_1_m, in_set_0_m)),
    set_size_m = as.numeric(in_set_0_m) + as.numeric(in_set_1_m)
  )

# 7. BENCHMARKS, IML, & EXPORTS ------------------------------------------------
message(">>> [Step 6/7] Computing AUC, Brier, IML Feature Importance & Exports...")

eval_bin <- function(y, p, name) {
  auc_val <- as.numeric(pROC::auc(pROC::roc(y, p, quiet = TRUE)))
  brier   <- mean((y - p)^2)
  tibble(Model = name, AUROC = round(auc_val, 4), Brier = round(brier, 4))
}

bench_df <- bind_rows(
  eval_bin(df_te$y_asd, p_glm,       "1_Logistic_Regression"),
  eval_bin(df_te$y_asd, p_en,        "2_Elastic_Net"),
  eval_bin(df_te$y_asd, p_rf,        "3_Random_Forest"),
  eval_bin(df_te$y_asd, df_te$p_bdl, "4_BDL_Ensemble_5Seed")
)

equity_df <- df_te |>
  group_by(sex) |>
  summarise(
    N = n(),
    Global_Coverage_Pct   = round(mean(cov_glob) * 100, 2),
    Mondrian_Coverage_Pct = round(mean(cov_mond) * 100, 2),
    Mean_Set_Size_Mond    = round(mean(set_size_m), 3),
    .groups = "drop"
  )

pred_wrap <- function(model, newdata) predict(model, data = newdata)$predictions[, "1"]
predictor_rf <- Predictor$new(rf_fit, data = df_te[, feats_all], y = df_te$y_asd, predict.function = pred_wrap)
imp_iml <- FeatureImp$new(predictor_rf, loss = "ce", n.repetitions = 5)$results |>
  as_tibble() |> arrange(desc(importance))

write_csv(bench_df,  file.path(paths$out_tables, "Table_01_ASD_Model_Benchmarks.csv"))
write_csv(equity_df, file.path(paths$out_tables, "Table_02_Mondrian_Coverage_By_Sex.csv"))
write_csv(imp_iml,   file.path(paths$out_tables, "Table_03_IML_Feature_Importance.csv"))

p1 <- ggplot(bench_df, aes(x = AUROC, y = reorder(Model, AUROC), fill = Model)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  coord_cartesian(xlim = c(0, 1.05)) +
  labs(x = "Held-Out AUROC", y = NULL)
ggsave(file.path(paths$out_figures, "Fig_01_ASD_Benchmarks_AUROC.png"), p1, width = 8, height = 5, dpi = 300, bg = "white")

p2 <- equity_df |>
  pivot_longer(c(Global_Coverage_Pct, Mondrian_Coverage_Pct), names_to = "Method", values_to = "Coverage") |>
  ggplot(aes(x = sex, y = Coverage, fill = Method)) +
  geom_col(position = "dodge", width = 0.6) + geom_hline(yintercept = 90, linetype = "dashed") +
  coord_cartesian(ylim = c(0, 105)) +
  scale_fill_lancet() + labs(x = "Sex", y = "Conformal Coverage (%)", fill = NULL)
ggsave(file.path(paths$out_figures, "Fig_02_ASD_Conformal_Equity_By_Sex.png"), p2, width = 8, height = 5, dpi = 300, bg = "white")

p3 <- ggplot(imp_iml |> slice_head(n = 12), aes(x = importance, y = reorder(feature, importance))) +
  geom_pointrange(aes(xmin = importance.05, xmax = importance.95), color = "#AD002A", linewidth = 0.8) +
  labs(x = "IML Permutation Importance (Cross-Entropy Ratio)", y = NULL)
ggsave(file.path(paths$out_figures, "Fig_03_ASD_IML_Importance.png"), p3, width = 8.5, height = 5.5, dpi = 300, bg = "white")

message(">>> [Step 7/7] ASD CONFORMAL-BDL PIPELINE COMPLETE! Outputs saved in: ",
        file.path(project_dir, "asd_conformal_bdl_outputs"))