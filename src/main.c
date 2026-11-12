#define _POSIX_C_SOURCE 200809L
#include "tsne.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static double maxabs(const double*x,size_t n){double m=0;for(size_t i=0;i<n;i++)if(fabs(x[i])>m)m=fabs(x[i]);return m;}
static double relerr(const double*x,const double*r,size_t n){double e=0;for(size_t i=0;i<n;i++)if(fabs(x[i]-r[i])>e)e=fabs(x[i]-r[i]);double d=maxabs(r,n);return d?e/d:e;}
static const char*basename2(const char*p){const char*s=strrchr(p,'/');return s?s+1:p;}
int main(int argc,char**argv){if(argc<2){fprintf(stderr,"usage: %s data/GRAPH [--threads N] [--theta X] [--leaf-size N] [--exact]\n",argv[0]);return 2;}const char*base=argv[1];int threads=1,leaf=8,exact=0;double theta=-1;for(int i=2;i<argc;i++){if(!strcmp(argv[i],"--threads")&&i+1<argc)threads=atoi(argv[++i]);else if(!strcmp(argv[i],"--theta")&&i+1<argc)theta=atof(argv[++i]);else if(!strcmp(argv[i],"--leaf-size")&&i+1<argc)leaf=atoi(argv[++i]);else if(!strcmp(argv[i],"--exact"))exact=1;else{fprintf(stderr,"unknown option %s\n",argv[i]);return 2;}}if(threads<1)return 2;parallel_set_threads(threads);
 graph_t W={0};state_t S={0};ref_t R={0};double t=now();if(read_graph(base,&W)||read_state(base,&S)||read_ref(base,&R)){fprintf(stderr,"failed reading graph/state/reference for %s\n",base);return 1;}double readtime=now()-t;if(W.n!=S.n||W.n!=R.n)return 1;if(theta<0)theta=S.theta;
 double*beta=calloc((size_t)W.n,sizeof(double)),*P=calloc((size_t)W.nnz,sizeof(double)),*A=calloc((size_t)2*W.n,sizeof(double)),*F=calloc((size_t)2*W.n,sizeof(double)),*G=calloc((size_t)2*W.n,sizeof(double));if(!beta||!P||!A||!F||!G)return 1;
 double ptime,atime,bt=0,ct=0,wt=0,et=0,gt,Z=0,mean=0;size_t maxv=0;t=now();if(compute_probabilities(&W,S.u,beta,P))return 1;ptime=now()-t;t=now();compute_attraction(&W,&S,P,A);atime=now()-t;free(P);
 quadtree_t tree={0};if(exact){t=now();if(compute_exact_repulsion(&S,F,&Z))return 1;et=now()-t;}else{t=now();if(quadtree_build(&S,leaf,&tree))return 1;bt=now()-t;t=now();quadtree_compute_centers(&S,&tree);ct=now()-t;t=now();if(compute_barnes_hut(&S,&tree,theta,F,&Z,&mean,&maxv))return 1;wt=now()-t;}
 t=now();assemble_gradient(W.n,A,F,G);gt=now()-t;
 printf("graph=%s backend=%s mode=%s threads=%d n=%lld nnz=%lld theta=%.6g\n",basename2(base),parallel_backend_name(),exact?"exact":"barnes-hut",threads,(long long)W.n,(long long)W.nnz,theta);if(!exact)printf("tree_depth=%d grid=%u mean_visits=%.2f max_visits=%zu\n",tree.depth,tree.grid_size,mean,maxv);
 printf("errors: beta_max_abs=%.6e beta_rel=%.6e Fattr_rel=%.6e Frep_rel=%.6e Z_rel=%.6e\n",({double m=0;for(int64_t i=0;i<W.n;i++)if(fabs(beta[i]-R.beta[i])>m)m=fabs(beta[i]-R.beta[i]);m;}),relerr(beta,R.beta,(size_t)W.n),relerr(A,R.Fattr,(size_t)2*W.n),relerr(F,R.Frep,(size_t)2*W.n),fabs(Z-R.Z)/fabs(R.Z));
 printf("seconds: read=%.6f P=%.6f attraction=%.6f tree=%.6f centers=%.6f walk=%.6f exact=%.6f gradient=%.6f\n",readtime,ptime,atime,bt,ct,wt,et,gt);
 if(mkdir("results",0755)!=0&&errno!=EEXIST){perror("mkdir results");return 1;}char out[512];snprintf(out,sizeof out,"results/%s-%s-%s.csv",basename2(base),parallel_backend_name(),exact?"exact":"bh");FILE*f=fopen(out,"w");if(!f){perror(out);return 1;}fprintf(f,"# Z=%.17g\nnode,beta,Fattr_x,Fattr_y,Frep_x,Frep_y,gradient_x,gradient_y\n",Z);for(int64_t i=0;i<W.n;i++)fprintf(f,"%lld,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",(long long)i,beta[i],A[2*i],A[2*i+1],F[2*i],F[2*i+1],G[2*i],G[2*i+1]);fclose(f);
 int fresh=access("results/timings.csv",F_OK)!=0;f=fopen("results/timings.csv","a");if(!f)return 1;if(fresh)fprintf(f,"graph,backend,mode,threads,n,nnz,theta,tree_depth,read_s,P_s,attraction_s,tree_s,centers_s,walk_s,exact_s,gradient_s\n");fprintf(f,"%s,%s,%s,%d,%lld,%lld,%.9g,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",basename2(base),parallel_backend_name(),exact?"exact":"bh",threads,(long long)W.n,(long long)W.nnz,theta,exact?-1:tree.depth,readtime,ptime,atime,bt,ct,wt,et,gt);fclose(f);printf("saved %s and results/timings.csv\n",out);
 quadtree_free(&tree);free(beta);free(A);free(F);free(G);free_graph(&W);free(S.Y0);free(R.beta);free(R.Fattr);free(R.Frep);return 0;}
