# Additional analyses for the four-stage TCGA nomogram. Data are read locally.
# Checksum of the original input (SHA256) F34ED2F8BD35716C0001AA502870D450986D1DE00877CD2892136ED0B8C876F8
library(survival)
options(digits=8)
args=commandArgs(trailingOnly=TRUE)
if (length(args)!=2) stop("Rscript tcga_validation.R original_TCGA_file.csv NEW_OUTDIR")
infile=args[1]
if (!file.exists(infile)) stop("Provide the original TCGA input CSV.")
rd=read.csv(infile,na.strings=c("","NA"))
if (!all(c("V1","OS","OS.time","Stage","Prob_zscore") %in% names(rd))) stop("Check the headers in the original archive.")
if (file.exists(args[2]) || !dir.create(args[2],recursive=TRUE)) stop("Choose a new output folder.")
setwd(args[2])
d=subset(rd,OS.time>0 & !is.na(OS) & is.finite(Prob_zscore) & !is.na(Stage))
d=data.frame(t=d$OS.time,y=d$OS,z=d$Prob_zscore,stage=factor(d$Stage,levels=c("I","II","III","IV")),id=d$V1)
stopifnot(nrow(d)==339,length(unique(d$id))==339,all(complete.cases(d)),all(d$y%in%0:1),sum(d$y)==115)
H=c(3,5); th=seq(0.05,0.90,by=.05)
B=500L
getw=function(x,h){
  # Reverse KM of censoring, marginal IPCW, cases T<=h, controls T>h.
  ts=sort(unique(x$t)); k=match(x$t,ts)
  nr=rev(cumsum(rev(tabulate(k,length(ts)))))
  cen=tabulate(k[x$y==0],length(ts))
  G=c(1,cumprod(1-cen/nr))
  fail=(x$y==1 & x$t<=h)
  at=x$t>h
  w=numeric(nrow(x))
  w[fail]=1/G[k[fail]]
  w[at]=1/G[1+sum(ts<=h)]
  stopifnot(all(is.finite(w)),sum(fail)>0,sum(at)>0)
  list(fail=fail,at=at,w=w)
}
calcauc=function(rr,u) {
  x=outer(rr[u$fail],rr[u$at],"-")
  weighted.mean(rowMeans((x>0)+0.5*(x==0)),u$w[u$fail])
}
forms=list(both=Surv(t,y)~z+stage,score=Surv(t,y)~z,tnm=Surv(t,y)~stage)
pred=function(x) {
  lapply(forms,function(form){
    fit=coxph(form,data=x,ties="efron",control=coxph.control(iter.max=35),x=TRUE,y=TRUE,model=TRUE)
    stopifnot(all(is.finite(coef(fit))),max(abs(coef(fit)))<17)
    bh=basehaz(fit,centered=TRUE)
    lp=as.numeric(predict(fit,type='lp',newdata=d,reference='sample'))
    hz=bh$hazard[findInterval(H,bh$time)]
    risk=-expm1(-outer(exp(lp),hz))
    stopifnot(all(is.finite(risk)),all(risk>=0),all(risk<=1))
    list(lp=lp,risk=risk,coefs=coef(fit))
  })
}
full=pred(d);print(lapply(full,function(x)x$coefs))
I=seq_len(nrow(d))
paired=function(idx,pp){
  do.call(c,lapply(H,function(h){
    u=getw(d[idx,],h)
    au=vapply(pp,function(e)calcauc(e$lp[idx],u),numeric(1))
    allv=c(au,diff_score=unname(au[1]-au[2]),diff_stage=unname(au[1]-au[3]))
    setNames(allv,paste0(names(allv),'_',h))
  }))
}
orig=paired(I,full)
print(orig)
# Estimated uncertainty of fixed-score AUC contrasts using identical sampled patient IDs across models.
RNGkind("Mersenne-Twister","Inversion","Rejection")
set.seed(2026)
reps=t(replicate(B,paired(sample(I,replace=TRUE),full)))
ci=function(z,est) {
  lo=apply(z,2,quantile,probs=.025,type=7)
  hi=apply(z,2,quantile,probs=.975,type=7)
  data.frame(term=names(est),estimate=est,low=lo,high=hi,row.names=NULL)
}
pci=ci(reps,orig)
print(pci)
write.csv(pci,"paired_fixed_CI.csv",row.names=FALSE)
write.csv(reps,"paired_reps.csv",row.names=FALSE)
# Validation of the Cox components conditional on fixed outputs from HCNet.
# IPCW logistic calibration slope on log-odds of predicted risk for each time horizon.
# DCA net benefit = IPCW estimated TP fraction - FP fraction * pt/(1-pt).
measure=function(idx,pp){
  x=d[idx,]
  ans=lapply(seq_along(H),function(k){
   u=getw(x,H[k])
   w=u$w
   wt=w*u$fail
   wf=w*u$at
   # Uniform normalization improves comparability when both censorings and deaths occur on same day.
   n=sum(w)
   out=lapply(names(pp),function(name){
      rr=pp[[name]]$risk[idx,k]
      auc=calcauc(pp[[name]]$lp[idx],u)
      lp=qlogis(pmin(1-1e-10,pmax(1e-10,rr)))
      ok=w>0
      f=glm.fit(x=cbind(1,lp)[ok,,drop=FALSE],y=as.numeric(u$fail[ok]),weights=w[ok],family=quasibinomial(link='logit'))
      stopifnot(f$converged,is.finite(f$coefficients[2]))
      bs=weighted.mean((rr-as.numeric(u$fail))^2,w)
      pos=outer(rr,th,">=")
      nb=(colSums(wt*pos)-colSums(wf*pos)*th/(1-th))/n
      allv=c(auc=auc,slope=unname(f$coefficients[2]),Brier=bs,setNames(nb,paste0("NB",round(100*th))))
      setNames(allv,paste0(name,"_",H[k],"_",names(allv)))
   })
   unlist(out)
  })
  unlist(ans)
}
app=measure(I,full)
print(round(app[grepl("auc|slope|Brier|_NB30$",names(app))],5))
# Stratified patient bootstrap prevents absent stages in small groups (stage IV n=4).
# Refit all three Cox models on each bootstrap sample and evaluate each on that sample and the original cohort.
# Redraw only on numerical fitting failure, report exact counts.
set.seed(20261215)
groups=split(I,d$stage)
train=test=matrix(NA_real_,nrow=B,ncol=length(app),dimnames=list(NULL,names(app)))
fitboot=matrix(NA_real_,nrow=B,ncol=length(orig),dimnames=list(NULL,names(orig)))
notrun=character(0);b=0
while(b<B){
  ids=unlist(lapply(groups,function(g)sample(g,length(g),replace=TRUE)),use.names=FALSE)
  res=tryCatch(withCallingHandlers({
      p=pred(d[ids,])
      a=measure(ids,p);o=measure(I,p)
      stopifnot(identical(names(a),names(app)),all(is.finite(a)),all(is.finite(o)))
      list(a=a,o=o,pa=paired(ids,p))
    },warning=function(w) stop(conditionMessage(w),call.=FALSE)),error=function(e)conditionMessage(e))
  if(is.character(res)){
    notrun=c(notrun,res)
    if(length(notrun)>100) {print(table(notrun));stop('too many failed bootstrap fits')}
    next
  }
  b=b+1
  train[b,]=res$a;test[b,]=res$o;fitboot[b,]=res$pa
}
print(table(notrun))
delta=colMeans(train-test)
val=data.frame(term=names(app),apparent=app,optimism=delta,corrected=app-delta,row.names=NULL)
print(val[grepl("auc|slope|Brier|_NB30$|_NB50$",val$term),])
print(ci(fitboot,orig))
write.csv(ci(fitboot,orig),"paired_refit_CI.csv",row.names=FALSE)
write.csv(val,"validation.csv",row.names=FALSE)
write.csv(train-test,"optimism_reps.csv",row.names=FALSE)
print(sessionInfo())
capture.output(sessionInfo(), file="sessionInfo.txt")
# Confirm the definition and implementation of the horizon-specific probabilities.
for(nm in names(forms)){
  fit=coxph(forms[[nm]],d, ties="efron")
  s=summary(survfit(fit,newdata=d),times=H)$surv
  stopifnot(max(abs(s-t(1-full[[nm]]$risk))) < 1e-8)
}
# Verify apparent AUC using marginal Kaplan-Meier censoring weights from survival and
# a separate implementation based on counting control scores below each event score.
for (k in seq_along(H)){
  cases=which(d$y==1 & d$t<=H[k]); controls=which(d$t>H[k])
  km=survfit(Surv(t,1-y)~1,d)
  w=1/c(1,km$surv)[match(d$t[cases],km$time)]
  for (nm in names(forms)){
    risks=full[[nm]]$risk[,k]
    U=vapply(risks[cases],function(z)mean(risks[controls]<z)+.5*mean(risks[controls]==z),numeric(1))
    stopifnot(abs(weighted.mean(U,w)-orig[paste0(nm,"_",H[k])])<1e-10)
  }
}
cat("Analytic checks passed.\n")
# Audit only: different case sets and TNM encodings should not be pooled.
d$st_group=factor(ifelse(d$stage%in%c("III","IV"),"III/IV",as.character(d$stage)))
a=subset(rd,OS.time>0 & !is.na(OS) & is.finite(Prob_zscore))
print(summary(coxph(Surv(OS.time,OS)~Prob_zscore,a))$conf.int)
print(summary(coxph(Surv(t,y)~z+st_group,d))$conf.int)
print(summary(coxph(Surv(t,y)~z+stage,d))$conf.int)
print(table(d$stage,d$y))

write.csv(fitboot,"paired_refit_reps.csv",row.names=FALSE)

