#include "tsne.h"
typedef struct{const double*a,*r;double*g;} grad_ctx;
static void one(size_t i,void*p){grad_ctx*c=p;c->g[2*i]=4*(c->a[2*i]-c->r[2*i]);c->g[2*i+1]=4*(c->a[2*i+1]-c->r[2*i+1]);}
void assemble_gradient(int64_t n,const double*a,const double*r,double*g){grad_ctx c={a,r,g};parallel_for((size_t)n,one,&c);}
