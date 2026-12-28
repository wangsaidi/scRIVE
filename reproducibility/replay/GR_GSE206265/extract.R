# Local extraction only. No outcome comparisons or expression-driven filtering.
suppressPackageStartupMessages(library(Matrix))
stopifnot(file.exists("GR1.lock.json"),file.exists("private/source.xdr"),
          file.exists("private/source.json"),file.exists("private/unpack.json"))
dir.create("private/input", showWarnings=FALSE, recursive=TRUE)
setwd("private/input")
slot0 <- function(x,k) attr(x,k,exact=TRUE)
linefile <- function(x,p) writeLines(enc2utf8(as.character(x)),p,useBytes=TRUE)
obj <- readRDS("../source.xdr")
assays <- slot0(obj,"assays")
meta <- slot0(obj,"meta.data")
stopifnot(is.data.frame(meta))
info <- c(paste("n_cells",nrow(meta)),paste("meta",names(meta)),paste("assays",names(assays)))
for (a in names(assays)) {
  m <- slot0(assays[[a]],"counts")
  info <- c(info,paste("counts",a,class(m)[1],paste(dim(m),collapse="x")))
}
linefile(info,"schema.txt")
stopifnot(all(c("cell.type","visit","alt.subject.id") %in% names(meta)))
ids <- rownames(meta)
stopifnot(!anyDuplicated(ids),all(nzchar(ids)))
donor <- trimws(as.character(meta[["alt.subject.id"]]))
vis <- trimws(as.character(meta[["visit"]]))
at0 <- !is.na(vis) & vis == "Day 0"
tech <- tolower(donor) %in% c("control","unknown","", "na","n/a","unassigned") | is.na(donor)
idx <- which(at0 & !tech)
stopifnot(length(idx)>0)
rna <- slot0(assays[["RNA"]],"counts")
ant <- intersect(c("ADT","CITE","Protein","protein","Antibody Capture"),names(assays))
stopifnot(inherits(rna,"dgCMatrix"),identical(colnames(rna),ids),length(ant)==1L)
adt <- slot0(assays[[ant]],"counts")
stopifnot(identical(colnames(adt),ids),is.matrix(adt) || inherits(adt,"dgCMatrix"))
rm(assays,obj)
invisible(gc())
idx0 <- idx
idx <- idx0[diff(rna@p)[idx0]>0L]
stopifnot(length(idx)>0L, length(unique(donor[idx]))>=16L)
linefile(c(paste("day0",sum(at0)),paste("controls_or_missing_removed",sum(tech&at0)),
           paste("zero_nnz_removed",length(idx0)-length(idx)),
           paste("d0_positive",length(idx)),paste("D0_donors",length(unique(donor[idx]))),
           paste("protein_assay",ant)),"inclusion.txt")
linefile(ids[idx],"ids.txt")
linefile(donor[idx],"donors.txt")
lab <- as.character(meta[["cell.type"]])[idx]
lab[is.na(lab) | !nzchar(lab)] <- "__SCRIVE_MISSING__"
linefile(lab,"labels.sealed.txt")
rm(meta,ids,lab)
invisible(gc())
# Preserve exact counts. R column-major genes x cells == C row-major cells x genes.
dump_counts <- function(m,key) {
  stopifnot(!anyDuplicated(rownames(m)),all(nzchar(rownames(m))))
  linefile(rownames(m),paste0(key,".features.txt"))
  if(is.matrix(m)){
    con <- file(paste0(key,".dense"),"wb")
    on.exit(close(con))
  } else {
    p <- c(0,cumsum(as.double(diff(m@p)[idx])))
    stopifnot(max(p) < .Machine$integer.max)
    writeBin(as.integer(p),paste0(key,".indptr"),endian="little")
    ico <- file(paste0(key,".indices"),"wb")
    con <- file(paste0(key,".counts"),"wb")
    on.exit({close(ico);close(con)})
  }
  for(first in seq.int(1,length(idx),by=8000L)){
    rows <- idx[first:min(length(idx),first+7999L)]
    b <- m[,rows,drop=FALSE]
    if(is.matrix(b)){
      v <- as.double(b)
    } else {
      stopifnot(all(diff(b@p)==diff(m@p)[rows]))
      v <- b@x
      writeBin(b@i,ico,endian="little")
    }
    stopifnot(all(is.finite(v)),all(v>=0),all(v==floor(v)),max(v,0)<.Machine$integer.max)
    writeBin(as.integer(v),con,endian="little")
  }
}
dump_counts(rna,"rna")
dump_counts(adt,"protein.sealed")
linefile(c("source column order unchanged","RNA and ADT matched by unique cell ID",R.version.string),"done.txt")
cat("D0 schema verified, local input ready\n")
