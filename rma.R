# Optional adapter for one homogeneous, affy-supported CEL normalization set.
# Example: Rscript rma.R input/arrays.tsv input/probes.tsv
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript rma.R arrays.tsv probes.tsv")
if (!requireNamespace("affy", quietly = TRUE) || !requireNamespace("Biobase", quietly = TRUE)) {
  stop("Install Bioconductor affy, Biobase and the correct CDF package for this chip design.")
}
manifest <- normalizePath(args[1], mustWork = TRUE)
tab <- read.delim(manifest, check.names = FALSE, colClasses = "character",
                  na.strings = character(), quote = "", comment.char = "")
if (!all(c("sample_id","cel") %in% names(tab)) || nrow(tab) < 2L ||
    anyDuplicated(tab$sample_id) || any(!nzchar(tab$sample_id)) ||
    any(trimws(tab$sample_id) != tab$sample_id) ||
    any(tab$sample_id %in% c("feature_id", "gene_id"))) {
  stop("Supply at least two rows with unique sample_id and relative cel paths.")
}
paths <- normalizePath(file.path(dirname(manifest), tab$cel), mustWork = TRUE)
if (anyDuplicated(paths) || any(!grepl("\\.cel(\\.gz)?$", paths, ignore.case = TRUE))) {
  stop("Each array must have a distinct .CEL or .CEL.gz file.")
}
raw <- affy::ReadAffy(filenames = paths, sampleNames = tab$sample_id, verbose = FALSE)
es <- affy::rma(raw, background = TRUE, normalize = TRUE, verbose = FALSE)
x <- Biobase::exprs(es)
if (!identical(colnames(x), tab$sample_id) || !all(is.finite(x)) ||
    is.null(rownames(x)) || anyDuplicated(rownames(x))) {
  stop("Verify sample IDs, probe-set definitions and the CEL normalization set.")
}
output <- data.frame(feature_id = rownames(x), x, check.names = FALSE)
dir.create(dirname(args[2]), recursive = TRUE, showWarnings = FALSE)
write.table(output, args[2], quote = FALSE, sep = "\t", row.names = FALSE)
writeLines(capture.output(sessionInfo()), paste0(args[2], ".session.txt"))
message(ncol(x), " arrays normalized together, ", nrow(x), " probe sets")
