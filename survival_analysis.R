#!/usr/bin/env Rscript
# Reconstructed evaluation of fixed HCNet scores. See docs/survival.md.
# Usage: Rscript survival_analysis.R predictions.tsv output_directory [B]
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% 2:3) stop("Usage: Rscript survival_analysis.R predictions.tsv OUTDIR [B]")
infile <- args[1]
out <- args[2]
B <- if (length(args) == 3) as.numeric(args[3]) else 0
if (!is.finite(B) || B < 0 || B != floor(B)) stop("B must be a nonnegative integer")
set.seed(2026)
options(digits = 15)

raw <- read.delim(infile, colClasses = "character", na.strings = c("", "NA", "NaN"),
                  check.names = FALSE, fill = FALSE, strip.white = TRUE, comment.char = "")
required <- c("sample_id","patient_id","cohort","split","event","time_months",
              "survival_event","risk_score")
if (!nrow(raw) || anyDuplicated(names(raw)) || !all(required %in% names(raw)))
    stop("Input must be nonempty with unique column names and fields: ", paste(required, collapse=", "))
for (nm in required[1:4]) {
    if (anyNA(raw[[nm]]) || any(!nzchar(trimws(raw[[nm]])))) stop("Missing identifier: ", nm)
}
if (anyDuplicated(raw$sample_id)) stop("Sample IDs must be globally unique")
if (!all(raw$split %in% c("train","val","test","external"))) stop("Unrecognized split")
for (nm in c("time_months","survival_event","risk_score")) {
    v <- suppressWarnings(as.numeric(raw[[nm]]))
    if (any(!is.na(raw[[nm]]) & !is.finite(v))) stop("Invalid numeric data in ", nm)
    raw[[nm]] <- v
}
if (any(!is.na(raw$survival_event) & !raw$survival_event %in% 0:1))
    stop("survival_event must be 0, 1 or missing")
if (!"stage" %in% names(raw)) raw$stage <- NA_character_
raw$stage <- factor(toupper(trimws(raw$stage)), levels = c("I","II","III","IV"))
raw$set <- ifelse(raw$split == "external", paste0("external_",raw$cohort), raw$split)
raw$status <- with(raw, ifelse(is.na(time_months), "missing_time",
                     ifelse(time_months <= 0, "nonpositive_time",
                     ifelse(is.na(survival_event), "missing_survival_event",
                     ifelse(is.na(risk_score), "missing_score","eligible")))))
raw$repeated <- duplicated(raw$patient_id) | duplicated(raw$patient_id, fromLast = TRUE)
raw$cross_set <- as.logical(ave(seq_len(nrow(raw)), raw$patient_id,
                    FUN = function(i) length(unique(raw$set[i])) > 1))
if (any(raw$cross_set)) warning("Patient overlap across evaluation sets. Review repeated_patients.tsv.")
if (any(raw$repeated)) warning("Retaining repeated profiles. Inspect patient IDs before interpretation.")
if (!dir.exists(out) && !dir.create(out, recursive = TRUE)) stop("Cannot create output directory")
save_tsv <- function(x, filename) {
    write.table(x, file.path(out, filename), sep = "\t", quote = FALSE,
                row.names = FALSE, na = "NA", fileEncoding = "UTF-8")
}
save_tsv(raw[raw$repeated, c("sample_id","patient_id","set","cohort","cross_set","status")],
         "repeated_patients.tsv")
writeLines(c(paste("Input MD5", unname(tools::md5sum(infile))),
             paste("Bootstrap draws",B,"seed 2026"), capture.output(sessionInfo())),
           file.path(out,"sessionInfo.txt"))

# Marginal censoring survival. At an event time use the left limit G(t-).
# Controls observed beyond h share 1/G(h), which cancels in normalized AUC.
ipcw_auc <- function(x, h) {
    cases <- x$survival_event == 1 & x$time_months <= h
    controls <- x$time_months > h
    if (!any(cases) || !any(controls)) return(NA_real_)
    times <- sort(unique(x$time_months))
    k <- match(x$time_months, times)
    nrisk <- rev(cumsum(rev(tabulate(k, length(times)))))
    censored <- tabulate(k[x$survival_event == 0], length(times))
    G <- c(1, cumprod(1 - censored / nrisk))
    gcase <- G[k[cases]]
    if (any(gcase <= 0) || G[1 + sum(times <= h)] <= 0) return(NA_real_)
    a <- x$risk_score[cases]
    b <- sort(x$risk_score[controls])
    # Average of strict and inclusive counts gives half credit for tied scores.
    wins <- (findInterval(a,b,left.open=TRUE) + findInterval(a,b)) / 2
    weighted.mean(wins / length(b), 1 / gcase)
}

metrics <- function(x) {
    C <- NA_real_
    if (nrow(x) >= 2 && any(x$survival_event == 1)) {
        C <- concordance(Surv(time_months, survival_event) ~ risk_score, data = x,
                         reverse = TRUE, timewt = "n")$concordance
        if (!is.finite(C)) C <- NA_real_
    }
    c(c_index = unname(C), auc_36m = ipcw_auc(x,36), auc_60m = ipcw_auc(x,60))
}

# Case resampling is by patient, retaining all of the selected patient's records.
bootstrap <- function(x, point, group) {
    indices <- split(seq_len(nrow(x)), x$patient_id)
    m <- length(indices)
    draws <- matrix(NA_real_, B, length(point))
    if (m >= 2) for (i in seq_len(B)) {
        rows <- unlist(indices[sample.int(m, m, replace=TRUE)], use.names = FALSE)
        draws[i,] <- metrics(x[rows,,drop=FALSE])
    }
    valid <- colSums(is.finite(draws))
    limits <- vapply(seq_along(point), function(k) {
        if (!is.finite(point[k]) || B < 100 || valid[k] < 0.9 * B)
            return(c(NA_real_, NA_real_))
        unname(quantile(draws[,k], c(.025,.975), na.rm = TRUE, type = 7))
    }, numeric(2))
    data.frame(set = group, metric = names(point), estimate = unname(point),
               lower95 = limits[1,], upper95 = limits[2,], requested = B, valid = valid)
}

# Report the coefficient of the score per SD within each fitted model.
cox_score <- function(x, group, adjusted = FALSE) {
    if (adjusted) x <- x[!is.na(x$stage),,drop=FALSE]
    x$stage <- droplevels(x$stage)
    clustered <- anyDuplicated(x$patient_id) > 0
    ans <- data.frame(set = group, model = if (adjusted) "score_plus_stage" else "score_only",
                      n = nrow(x), deaths = sum(x$survival_event), score_sd = sd(x$risk_score),
                      clustered = clustered, HR = NA_real_, lower95 = NA_real_,
                      upper95 = NA_real_, p = NA_real_, status = "ok")
    if (adjusted && nlevels(x$stage) < 2) ans$status <- "insufficient_stage_levels"
    else if (length(unique(x$patient_id)) < 2 || !ans$deaths ||
             !is.finite(ans$score_sd) || ans$score_sd <= 0) ans$status <- "insufficient_variation"
    if (ans$status != "ok") return(ans)
    x$z <- as.vector(scale(x$risk_score))
    f <- if (adjusted) Surv(time_months,survival_event) ~ z + stage else
                      Surv(time_months,survival_event) ~ z
    # Suppress unstable or singular estimates and retain an auditable reason.
    tryCatch({
        fit <- if (clustered) coxph(f, data=x, ties="efron", cluster=patient_id, singular.ok=FALSE) else
                              coxph(f, data=x, ties="efron", singular.ok=FALSE)
        beta <- unname(coef(fit)["z"])
        se <- sqrt(vcov(fit)["z","z"])
        ci <- exp(beta + qnorm(c(.025,.975)) * se)
        if (!all(is.finite(c(beta,se,ci))) || se <= 0 || any(ci <= 0)) stop("Unstable estimate")
        ans$HR <- exp(beta)
        ans$lower95 <- ci[1]
        ans$upper95 <- ci[2]
        ans$p <- 2 * pnorm(-abs(beta / se))
        ans
    }, warning = function(w) {ans$status <- conditionMessage(w); ans},
       error = function(e) {ans$status <- conditionMessage(e); ans})
}

evaluate <- function(x) {
    group <- x$set[1]
    d <- x[x$status == "eligible",,drop=FALSE]
    cutoff <- median(d$risk_score)
    d$band <- ifelse(d$risk_score >= cutoff, "High", "Low")
    x$risk_group <- d$band[match(x$sample_id, d$sample_id)]
    logrank <- NA_real_
    if (length(unique(d$band)) == 2 && sum(d$survival_event) && !anyDuplicated(d$patient_id)) {
        test <- tryCatch(survdiff(Surv(time_months,survival_event) ~ band, data=d),
                         error = function(e) NULL)
        if (!is.null(test) && is.finite(test$chisq)) logrank <- pchisq(test$chisq,1,lower.tail=FALSE)
    }
    pt <- metrics(d)
    summary <- data.frame(set=group, n_input=nrow(x), n_used=nrow(d),
                          n_patients=length(unique(d$patient_id)), deaths=sum(d$survival_event),
                          censored=sum(d$survival_event==0), median_score=cutoff,
                          low=sum(d$band=="Low"), high=sum(d$band=="High"), logrank_p=logrank,
                          cases_36m=sum(d$time_months<=36 & d$survival_event==1),
                          controls_36m=sum(d$time_months>36),
                          cases_60m=sum(d$time_months<=60 & d$survival_event==1),
                          controls_60m=sum(d$time_months>60), as.list(pt))
    km <- data.frame(set=character(),risk_group=character(),time_months=numeric(),
                     at_risk=integer(),deaths=integer(),censored=integer(),survival=numeric())
    ticks <- seq(0,60,12)
    curves <- list()
    numbers <- list()
    colors <- c(Low="#286596", High="#BD4919")
    for (b in names(colors)) {
        s <- d[d$band==b,,drop=FALSE]
        numbers[[b]] <- data.frame(set=group,risk_group=b,time_months=ticks,
                               at_risk=vapply(ticks,function(t) sum(s$time_months >= t),integer(1)))
        if (!nrow(s)) next
        fit <- survfit(Surv(time_months,survival_event) ~ 1, data=s)
        curves[[b]] <- fit
        km <- rbind(km, data.frame(set=group,risk_group=b,time_months=fit$time,
                        at_risk=fit$n.risk,deaths=fit$n.event,censored=fit$n.censor,survival=fit$surv))
    }
    par(mar=c(8,4.5,3.5,1))
    plot(NA, xlim=c(0,60), ylim=c(0,1), xaxs="i", yaxs="i", xaxt="n",
         xlab="Time since baseline (months)", ylab="Overall survival probability", main=group)
    axis(1,at=ticks)
    if (!nrow(d)) text(30,.5,"No eligible records")
    for (b in names(curves)) {
        fit <- curves[[b]]
        lines(c(0,fit$time),c(1,fit$surv),type="s",col=colors[b],lwd=2)
        cens <- fit$n.censor>0
        points(fit$time[cens],fit$surv[cens],pch=3,cex=.65,col=colors[b])
    }
    title(sub="Numbers at risk",line=4)
    for (j in 1:2) {
        mtext(names(colors)[j],side=1,at=-4,line=4+j,col=colors[j],xpd=NA)
        mtext(numbers[[j]]$at_risk,side=1,at=ticks,line=4+j,col=colors[j],xpd=NA)
    }
    list(metrics=summary, eligibility=x[,c("sample_id","patient_id","cohort","set","status","risk_group")],
         cox=rbind(cox_score(d,group),cox_score(d,group,TRUE)), km=km,
         numbers_at_risk=do.call(rbind,numbers),
         bootstrap=if (B) bootstrap(d,pt,group) else NULL)
}

pdf(file.path(out,"km.pdf"), width=9, height=7, useDingbats=FALSE)
result <- tryCatch(lapply(split(raw,raw$set), evaluate), finally=dev.off())
for (name in names(result[[1]])) {
    if (name == "bootstrap" && !B) next
    save_tsv(do.call(rbind,lapply(result,"[[",name)), paste0(name,".tsv"))
}
message("Completed ",length(result)," survival sets. See ", file.path(out,"metrics.tsv"))
