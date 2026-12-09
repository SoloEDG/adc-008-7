#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdexcept>
static NSString* source=@R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Shape {uint m,k,n;};
kernel void gemm(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=acc;
}
kernel void fused(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=max(0.f,acc+bias[p.x]);
}
kernel void bias_add(device const float*in[[buffer(0)]],device const float*bias[[buffer(1)]],device float*out[[buffer(2)]],constant Shape&s[[buffer(3)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=in[p]+bias[p%s.n];}
kernel void relu(device const float*in[[buffer(0)]],device float*out[[buffer(1)]],constant Shape&s[[buffer(2)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=max(0.f,in[p]);}
// Variable-length causal recurrence: h_t = relu(W x_t + U h_{t-1} + bias).
// One threadgroup owns one sequence; its H threads walk the time axis together, with
// a threadgroup barrier between steps so h_{t-1} is fully visible before step t.
// Accumulation order and the relu-zero convention match seq::stepForward exactly.
struct CausalDims {uint positions;uint inputOffset;uint outputOffset;};
kernel void causal_seq(device const float* x[[buffer(0)]],
                       device const float* w[[buffer(1)]],
                       device const float* u[[buffer(2)]],
                       device const float* bias[[buffer(3)]],
                       device float* out[[buffer(4)]],
                       constant CausalDims& d[[buffer(5)]],
                       uint h[[thread_position_in_threadgroup]]){
 constexpr uint K=64,H=32;
 threadgroup float prev[H];
 threadgroup float cur[H];
 prev[h]=0.f;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint t=0;t<d.positions;++t){
  device const float* xt=x+d.inputOffset+t*K;
  float acc=bias[h];
  for(uint k=0;k<K;++k)acc+=xt[k]*w[k*H+h];
  for(uint p=0;p<H;++p)acc+=prev[p]*u[p*H+h];
  cur[h]=acc>0.f?acc:0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  prev[h]=cur[h];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[d.outputOffset+t*H+h]=cur[h];
 }
}
)METAL";
struct MetalContext {
 id<MTLDevice>device;id<MTLCommandQueue>queue;id<MTLLibrary>lib;
 MetalContext(){device=MTLCreateSystemDefaultDevice();if(!device)throw std::runtime_error("GPU blocked: no Metal device");queue=[device newCommandQueue];NSError*err=nil;MTLCompileOptions*opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;lib=[device newLibraryWithSource:source options:opts error:&err];if(!lib)throw std::runtime_error([[err description]UTF8String]);}
 id<MTLComputePipelineState> pipeline(NSString*name){NSError*err=nil;auto p=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];if(!p)throw std::runtime_error([[err description]UTF8String]);return p;}
};
