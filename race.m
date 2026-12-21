// Apple Silicon: FP32, one batch per submission, preallocated shared memory.
#import <Foundation/Foundation.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <time.h>
#include "problem.h"

enum { TRIALS = 31, METHODS = 5, FIRST_GPU = 3 };

static void require(BOOL ok, NSString *msg) {
    if (!ok) { NSLog(@"%@",msg); exit(1); }
}

// Each scalar in the input row contributes to 8 outputs at once.
static void neon(const float *x, const float *w, float *y, unsigned rows) {
    #pragma clang loop unroll_count(4)
    for (unsigned i=0; i<rows; i++, x+=IN, y+=OUT) {
        float32x4_t a = vdupq_n_f32(0), b = a;
        #pragma clang loop unroll(full)
        for (int k=0; k<IN; k++) {
            a = vfmaq_n_f32(a, vld1q_f32(w+k*OUT), x[k]);
            b = vfmaq_n_f32(b, vld1q_f32(w+k*OUT+4), x[k]);
        }
        vst1q_f32(y,a);
        vst1q_f32(y+4,b);
    }
}

static NSString *kernelSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void dense(device const float *x, constant float4 *w, "
    "device float4 *y, uint i [[thread_position_in_grid]]) {"
    " float4 a=0, b=0;"
    " for (uint k=0;k<16;k++) {"
    "   a+=x[i*16+k]*w[k*2]; b+=x[i*16+k]*w[k*2+1];"
    " } y[i*2]=a; y[i*2+1]=b; }";

static MPSMatrix *matrix(id<MTLBuffer> buf, unsigned rows, unsigned cols) {
    MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
        columns:cols rowBytes:cols*sizeof(float) dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

static int ascending(const void *a,const void *b) {
    double d=*(const double *)a-*(const double *)b;
    return (d>0)-(d<0);
}

static void race(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipe, unsigned batch) {
    id<MTLDevice> gpu=queue.device;
    unsigned rows=ROWS*batch;
    id<MTLBuffer> xb=[gpu newBufferWithLength:rows*IN*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> wb=[gpu newBufferWithLength:IN*OUT*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb=[gpu newBufferWithLength:rows*OUT*4 options:MTLResourceStorageModeShared];
    require(xb && wb && yb, @"Buffer allocation failed");
    float *x=xb.contents, *w=wb.contents, *y=yb.contents;
    for(unsigned i=0;i<rows*IN;i++) x[i]=sample(i);
    for(unsigned k=0;k<IN;k++)
        for(unsigned j=0;j<OUT;j++) w[k*OUT+j]=weight(k,j);

    MPSMatrix *X=matrix(xb,rows,IN), *W=matrix(wb,IN,OUT), *Y=matrix(yb,rows,OUT);
    MPSMatrixMultiplication *op=[[MPSMatrixMultiplication alloc] initWithDevice:gpu
        transposeLeft:NO transposeRight:NO resultRows:rows resultColumns:OUT
        interiorColumns:IN alpha:1 beta:0];
    const char *names[]={"CPU Accelerate","CPU NEON","CPU NEON 4 tasks","GPU MPS","GPU Metal"};
    double wall[METHODS][TRIALS], device[METHODS][TRIALS];
    // Rotate the order to distribute first-run and temperature effects.
    for(int t=-4;t<TRIALS;t++) {
        for(int offset=0;offset<METHODS;offset++) @autoreleasepool {
            int method=(t+METHODS+offset)%METHODS;
            if(t==-4 || t==TRIALS-1) memset(y,0xff,rows*OUT*4);
            id<MTLCommandBuffer> cmd=nil;
            uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if(method==0) {
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,OUT,IN,
                            1,x,IN,w,OUT,0,y,OUT);
            } else if(method==1) {
                neon(x,w,y,rows);
            } else if(method==2) {
                dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t part) {
                    size_t first=part*(rows/4);
                    neon(x+first*IN, w, y+first*OUT, rows/4);
                });
            } else {
                cmd=[queue commandBuffer];
                if(method==FIRST_GPU) {
                    [op encodeToCommandBuffer:cmd leftMatrix:X rightMatrix:W resultMatrix:Y];
                } else {
                    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:xb offset:0 atIndex:0];
                    [enc setBuffer:wb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(rows,1,1)
                       threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [enc endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            uint64_t elapsed=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
            if(method>=FIRST_GPU) require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description);
            if(t>=0) {
                wall[method][t]=elapsed/1e3;
                device[method][t]=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
            }
            if(t==-4 || t==TRIALS-1) {
                for(unsigned i=0;i<rows*OUT;i++) {
                    int expected=reference(i/OUT,i%OUT);
                    if(y[i]!=expected) {
                        fprintf(stderr,"%s mismatch index %u: %f vs %d\n",names[method],i,y[i],expected);
                        exit(2);
                    }
                }
            }
        }
    }
    printf("\n%u matrices    %u outputs checked    Y[0,0] = %.0f\n",batch,rows*OUT,y[0]);
    printf("method             wall median (us)    GPU interval (us)\n");
    for(int m=0;m<METHODS;m++) {
        qsort(wall[m],TRIALS,sizeof(double),ascending);
        qsort(device[m],TRIALS,sizeof(double),ascending);
        printf("%-18s %12.2f",names[m],wall[m][TRIALS/2]);
        if(m>=FIRST_GPU) printf(" %20.2f",device[m][TRIALS/2]);
        puts("");
    }
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil, @"Metal GPU unavailable");
        NSError *err=nil;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:kernelSource options:nil error:&err];
        require(lib!=nil,err.description);
        id<MTLComputePipelineState> pipe=[gpu newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"dense"] error:&err];
        require(pipe!=nil,err.description);
        id<MTLCommandQueue> queue=[gpu newCommandQueue];
        require(queue!=nil, @"Command queue unavailable");
        printf("%s   FP32   (4 x 16) @ (16 x 8)   median of %d\n",gpu.name.UTF8String,TRIALS);
        for(unsigned n=100;n<=100000;n*=10) @autoreleasepool { race(queue,pipe,n); }
    }
}
