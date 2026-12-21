// Same dot-product source on CPU and GPU. See deck/SOURCES.md for the test protocol.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include "problem.h"

#define DOT float sum=0; for(unsigned k=0;k<16;++k) sum += x[(i/8)*16+k]*w[k*8+(i%8)]; y[i]=sum;
#define STR1(...) #__VA_ARGS__
#define STR(...) STR1(__VA_ARGS__)
static NSString *shader = @"#include <metal_stdlib>\nusing namespace metal;\n"
 "kernel void mat(device const float*x, device const float*w, device float*y,"
 "uint i [[thread_position_in_grid]]) {" STR(DOT) "}";

static void check(BOOL ok, NSString *message){
    if(!ok){NSLog(@"%@",message);exit(1);}
}
static void measure(id<MTLCommandQueue> queue,id<MTLComputePipelineState> pipe,unsigned n){
    id<MTLDevice> gpu=queue.device;
    unsigned rows=n*ROWS,count=rows*OUT;
    id<MTLBuffer> X=[gpu newBufferWithLength:rows*IN*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> W=[gpu newBufferWithLength:IN*OUT*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> Y=[gpu newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
    check(X && W && Y,@"buffer allocation");
    float *x=X.contents,*w=W.contents,*y=Y.contents;
    for(unsigned i=0;i<rows*IN;i++) x[i]=sample(i);
    for(unsigned i=0;i<IN*OUT;i++) w[i]=weight(i/OUT,i%OUT);
    int *expected=malloc(count*sizeof(int));
    check(expected!=NULL,@"reference allocation");
    for(unsigned i=0;i<count;i++) expected[i]=reference(i/OUT,i%OUT);
    printf("{\"batch\":%u,\"outputs\":%u,\"samples_us\":[",n,count);
    for(int t=-4;t<31;t++){
        double cpu=0,device=0,wall=0;
        for(int j=0;j<2;j++) @autoreleasepool {
            BOOL metal=(t+4+j)%2;
            memset(y,0xff,count*4);
            id<MTLCommandBuffer> cmd=nil;
            if(metal){
                cmd=[queue commandBuffer];
                id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
                [e setComputePipelineState:pipe];
                [e setBuffer:X offset:0 atIndex:0];
                [e setBuffer:W offset:0 atIndex:1];
                [e setBuffer:Y offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [e endEncoding];
            }
            uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if(metal){ [cmd commit]; [cmd waitUntilCompleted]; }
            else for(unsigned i=0;i<count;i++){ DOT }
            double dt=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)/1e3;
            if(metal){
                check(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description);
                device=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
                check(device>0,@"Missing GPU timestamp");
                wall=dt;
            }else cpu=dt;
            for(unsigned i=0;i<count;i++) if(y[i]!=expected[i]){
                fprintf(stderr,"mismatch at %u\n",i);exit(2);
            }
        }
        if(t>=0)printf("%s[%.3f,%.3f,%.3f]",t?",\n":"",cpu,device,wall);
    }
    free(expected);
    printf("]}");
}
int main(void){
    @autoreleasepool {
        id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
        check(gpu!=nil,@"Metal GPU unavailable");
        NSError *error=nil;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:shader options:nil error:&error];
        check(lib!=nil,error.description);
        id<MTLComputePipelineState> pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mat"] error:&error];
        check(pipe!=nil,error.description);
        id<MTLCommandQueue> queue=[gpu newCommandQueue];
        check(queue!=nil,@"queue");
        printf("{\"device\":\"%s\",\"dtype\":\"FP32\",\"warmups\":4,\"columns\":[\"CPU loop\",\"GPU interval\",\"GPU commit to completion\"],\"runs\":[\n",gpu.name.UTF8String);
        measure(queue,pipe,1000);puts(",");
        measure(queue,pipe,100000);puts("]}");
    }
}
