#include "tsne.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
typedef struct { const state_t *S; quadtree_t *T; atomic_size_t *counts; } key_ctx;
static uint64_t morton(uint32_t x,uint32_t y,int depth){uint64_t k=0;for(int b=depth-1;b>=0;--b)k=(k<<2)|(((x>>b)&1U)<<1)|((y>>b)&1U);return k;}
static void key_point(size_t i,void *p){key_ctx*c=p;quadtree_t*T=c->T;double scale=T->grid_size/T->side;int64_t x=(int64_t)floor((c->S->Y0[2*i]-T->root_x)*scale),y=(int64_t)floor((c->S->Y0[2*i+1]-T->root_y)*scale);if(x<0)x=0;if(y<0)y=0;if((uint64_t)x>=T->grid_size)x=T->grid_size-1;if((uint64_t)y>=T->grid_size)y=T->grid_size-1;T->point_key[i]=morton((uint32_t)x,(uint32_t)y,T->depth);atomic_fetch_add(&c->counts[T->point_key[i]],1);}
typedef struct {quadtree_t*T;atomic_size_t*cursor;} scatter_ctx;
static void scatter(size_t i,void*p){scatter_ctx*c=p;size_t leaf=c->T->point_key[i];size_t pos=atomic_fetch_add(&c->cursor[leaf],1);c->T->point_order[pos]=i;}
int quadtree_build(const state_t*S,int target,quadtree_t*T){
 if(!S||!T||S->n<=0)return -1;memset(T,0,sizeof(*T));if(target<1)target=8;
 T->depth=S->n<=target?0:(int)floor(log((double)S->n/target)/log(4.0)+0.5);if(T->depth<0)T->depth=0;if(T->depth>14)T->depth=14;
 T->grid_size=1U<<T->depth;T->nleaves=(size_t)1U<<(2*T->depth);
 double minx=S->Y0[0],maxx=minx,miny=S->Y0[1],maxy=miny;for(int64_t i=1;i<S->n;i++){double x=S->Y0[2*i],y=S->Y0[2*i+1];if(x<minx)minx=x;if(x>maxx)maxx=x;if(y<miny)miny=y;if(y>maxy)maxy=y;}
 T->side=fmax(maxx-minx,maxy-miny);if(!(T->side>0)||!isfinite(T->side))T->side=1;T->root_x=.5*(minx+maxx)-.5*T->side;T->root_y=.5*(miny+maxy)-.5*T->side;
 T->level_offset=calloc((size_t)T->depth+1,sizeof(size_t));if(!T->level_offset)return -1;size_t total=0,levelcells=1;for(int l=0;l<=T->depth;l++){T->level_offset[l]=total;total+=levelcells;if(l<T->depth)levelcells*=4;}T->nnodes=total;
 T->point_key=malloc((size_t)S->n*sizeof(uint64_t));T->point_order=malloc((size_t)S->n*sizeof(size_t));T->leaf_start=malloc(T->nleaves*sizeof(size_t));T->count=calloc(total,sizeof(size_t));T->sum_x=calloc(total,sizeof(double));T->sum_y=calloc(total,sizeof(double));T->center_x=calloc(total,sizeof(double));T->center_y=calloc(total,sizeof(double));atomic_size_t*counts=malloc(T->nleaves*sizeof(*counts));
 if(!T->point_key||!T->point_order||!T->leaf_start||!T->count||!T->sum_x||!T->sum_y||!T->center_x||!T->center_y||!counts){free(counts);quadtree_free(T);return -1;}
 for(size_t i=0;i<T->nleaves;i++)atomic_init(&counts[i],0);key_ctx kc={S,T,counts};parallel_for((size_t)S->n,key_point,&kc);
 size_t run=0,off=T->level_offset[T->depth];for(size_t l=0;l<T->nleaves;l++){T->leaf_start[l]=run;T->count[off+l]=atomic_load(&counts[l]);run+=T->count[off+l];}
 atomic_size_t*cursor=malloc(T->nleaves*sizeof(*cursor));if(!cursor){free(counts);quadtree_free(T);return -1;}for(size_t l=0;l<T->nleaves;l++)atomic_init(&cursor[l],T->leaf_start[l]);scatter_ctx sc={T,cursor};parallel_for((size_t)S->n,scatter,&sc);free(cursor);free(counts);return run==(size_t)S->n?0:-1;
}
typedef struct{const state_t*S;quadtree_t*T;} leaf_ctx;
static void leaf_center(size_t l,void*p){leaf_ctx*c=p;quadtree_t*T=c->T;size_t cell=T->level_offset[T->depth]+l,n=T->count[cell],begin=T->leaf_start[l];double x=0,y=0;for(size_t k=begin;k<begin+n;k++){size_t i=T->point_order[k];x+=c->S->Y0[2*i];y+=c->S->Y0[2*i+1];}T->sum_x[cell]=x;T->sum_y[cell]=y;if(n){T->center_x[cell]=x/n;T->center_y[cell]=y/n;}}
typedef struct{quadtree_t*T;int level;} parent_ctx;
static void parent_center(size_t prefix,void*p){parent_ctx*c=p;quadtree_t*T=c->T;size_t par=T->level_offset[c->level]+prefix,base=T->level_offset[c->level+1]+4*prefix,n=0;double x=0,y=0;for(size_t q=0;q<4;q++){size_t j=base+q;n+=T->count[j];x+=T->sum_x[j];y+=T->sum_y[j];}T->count[par]=n;T->sum_x[par]=x;T->sum_y[par]=y;if(n){T->center_x[par]=x/n;T->center_y[par]=y/n;}}
void quadtree_compute_centers(const state_t*S,quadtree_t*T){leaf_ctx lc={S,T};parallel_for(T->nleaves,leaf_center,&lc);for(int l=T->depth-1;l>=0;l--){size_t n=(size_t)1U<<(2*l);parent_ctx pc={T,l};parallel_for(n,parent_center,&pc);}}
void quadtree_free(quadtree_t*T){if(!T)return;free(T->level_offset);free(T->point_key);free(T->leaf_start);free(T->point_order);free(T->count);free(T->sum_x);free(T->sum_y);free(T->center_x);free(T->center_y);memset(T,0,sizeof(*T));}
