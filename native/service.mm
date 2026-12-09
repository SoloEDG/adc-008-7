#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "kernels.hpp"
#include "metal_core.hpp"
#include "sequence_core.hpp"
#include <array>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <sys/resource.h>

using Clock=std::chrono::steady_clock;
using namespace seq;

struct VectorRequest {std::string id;std::vector<float> x;Clock::time_point accepted;};
enum class Kind {Vector, OneShot, Append};
struct Job {
 Kind kind=Kind::Vector;
 std::string id, sessionId;
 std::vector<float> payload;
 size_t limit=DEFAULT_MAX_CONTEXT;
 bool truncate=false;
 Clock::time_point accepted;
};
static double millis(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
static double percentile(std::vector<double> v,double q){if(v.empty())return 0;std::sort(v.begin(),v.end());return v[size_t(q*(v.size()-1))];}
static std::string hexDigest(const unsigned char* digest){std::ostringstream out;out<<std::hex<<std::setfill('0');for(size_t i=0;i<CC_SHA256_DIGEST_LENGTH;++i)out<<std::setw(2)<<int(digest[i]);return out.str();}
static std::string sha256(const std::string& data){unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.data(),CC_LONG(data.size()),digest);return hexDigest(digest);}
static std::string esc(const std::string& s){
 std::string out="\"";
 for(char c:s){
  switch(c){
   case '"':out+="\\\"";break;case '\\':out+="\\\\";break;
   case '\n':out+="\\n";break;case '\r':out+="\\r";break;case '\t':out+="\\t";break;
   default:
    if((unsigned char)c<0x20){char buf[8];std::snprintf(buf,sizeof(buf),"\\u%04x",(unsigned char)c);out+=buf;}
    else out.push_back(c);
  }
 }
 out.push_back('"');return out;
}

int main(int argc,char**argv){@autoreleasepool{try{
 std::string mode="stdin",trace="";size_t maxBatch=16,maxQueued=256;bool summaryOnly=false,verify=false;
 for(int i=1;i<argc;++i){std::string key=argv[i];if(key=="--summary-only"){summaryOnly=true;continue;}if(key=="--verify"){verify=true;continue;}
  if(i+1>=argc)throw std::runtime_error("option needs value: "+key);std::string value=argv[++i];
  if(key=="--mode")mode=value;else if(key=="--trace")trace=value;
  else if(key=="--batch")maxBatch=std::stoul(value);else if(key=="--queue")maxQueued=std::stoul(value);
  else throw std::runtime_error("unknown option: "+key);
 }
 if((mode!="stdin"&&mode!="replay")||(mode=="replay"&&trace!="burst"&&trace!="sparse"&&trace!="causal")||maxBatch<1||maxBatch>32||maxQueued<1||maxQueued>100000)throw std::runtime_error("invalid service configuration");

 MetalContext ctx;
 auto fusedPipeline=ctx.pipeline(@"fused");
 auto causalPipeline=ctx.pipeline(@"causal_seq");
 Input model({1,64,32});
 SequenceModel seqModel;

 // Legacy vector GEMM buffers.
 id<MTLBuffer> a=[ctx.device newBufferWithLength:maxBatch*64*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> b=[ctx.device newBufferWithBytes:model.b.data() length:model.b.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> bias=[ctx.device newBufferWithBytes:model.bias.data() length:model.bias.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> y=[ctx.device newBufferWithLength:maxBatch*32*4 options:MTLResourceStorageModeShared];
 // Causal sequence buffers, sized to the maximum context window.
 id<MTLBuffer> sx=[ctx.device newBufferWithLength:LIMIT_MAX*K*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> sw=[ctx.device newBufferWithBytes:seqModel.w.data() length:seqModel.w.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> su=[ctx.device newBufferWithBytes:seqModel.u.data() length:seqModel.u.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> sb=[ctx.device newBufferWithBytes:seqModel.bias.data() length:seqModel.bias.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> sy=[ctx.device newBufferWithLength:LIMIT_MAX*H*4 options:MTLResourceStorageModeShared];
 if(!a||!b||!bias||!y||!sx||!sw||!su||!sb||!sy)throw std::runtime_error("Metal allocation failed");

 std::string modelBytes((const char*)model.b.data(),model.b.size()*sizeof(float));modelBytes.append((const char*)model.bias.data(),model.bias.size()*sizeof(float));
 modelBytes.append((const char*)seqModel.w.data(),seqModel.w.size()*4);modelBytes.append((const char*)seqModel.u.data(),seqModel.u.size()*4);modelBytes.append((const char*)seqModel.bias.data(),seqModel.bias.size()*4);
 const std::string modelDigest=sha256(modelBytes);
 const size_t ownedMetal=(size_t)a.allocatedSize+(size_t)b.allocatedSize+(size_t)bias.allocatedSize+(size_t)y.allocatedSize
                       +(size_t)sx.allocatedSize+(size_t)sw.allocatedSize+(size_t)su.allocatedSize+(size_t)sb.allocatedSize+(size_t)sy.allocatedSize;
 size_t sampledDevicePeak=ctx.device.currentAllocatedSize,queuePeak=0,logicalPeak=0;
 std::mutex queueMutex,outputMutex;std::condition_variable cv,drainCv;
 std::deque<Job> queue;std::set<std::string> seen;std::map<std::string,SessionState> sessions;
 bool done=false;size_t accepted=0,rejected=0,completed=0,failed=0,batches=0,inflight=0;
 size_t seqAccepted=0,vectorAccepted=0;double maxError=0,maxSegmentDrift=0;size_t driftPositions=0,segmentComparisons=0;
 std::vector<double> latency,waits,gpuSamples;std::vector<size_t> batchSizes;
 struct StoredSequence{std::string id;std::vector<float> rows;bool truncated;};
 std::vector<StoredSequence> storedSequences;std::mutex storeMutex;
 CC_SHA256_CTX inputHash;CC_SHA256_Init(&inputHash);std::string tracePrefix=mode+":"+trace+":v2\n";CC_SHA256_Update(&inputHash,tracePrefix.data(),CC_LONG(tracePrefix.size()));
 auto emit=[&](const std::string& line){std::lock_guard<std::mutex> lock(outputMutex);std::cout<<line<<'\n'<<std::flush;};
 auto reject=[&](const std::string&id,const std::string&reason){++rejected;emit("{\"type\":\"reject\",\"id\":"+esc(id)+",\"reason\":"+esc(reason)+"}");};

 auto enqueue=[&](Job job){
  if(!validToken(job.id)){reject("","invalid_id");return;}
  if(job.kind==Kind::Vector){
   if(job.payload.size()!=64){reject(job.id,"invalid_vector_length");return;}
   for(float v:job.payload)if(!std::isfinite(v)){reject(job.id,"nonfinite_vector");return;}
  }else{
   if(!validLimit(job.limit)){reject(job.id,reasonText(RejectReason::InvalidLimit));return;}
   if(job.payload.empty()||job.payload.size()%K!=0){reject(job.id,reasonText(RejectReason::EmptySequence));return;}
   for(float v:job.payload)if(!std::isfinite(v)){reject(job.id,reasonText(RejectReason::NonFinite));return;}
   if(job.kind==Kind::Append&&!validToken(job.sessionId)){reject(job.id,"invalid_id");return;}
  }
  std::lock_guard<std::mutex> lock(queueMutex);
  if(queue.size()>=maxQueued){reject(job.id,"queue_full");return;}
  if(seen.count(job.id)){reject(job.id,"duplicate_id");return;}
  CC_SHA256_Update(&inputHash,job.id.data(),CC_LONG(job.id.size()));const char separator='\0';CC_SHA256_Update(&inputHash,&separator,1);CC_SHA256_Update(&inputHash,job.payload.data(),CC_LONG(job.payload.size()*sizeof(float)));
  job.accepted=Clock::now();seen.insert(job.id);queue.push_back(std::move(job));++accepted;++inflight;queuePeak=std::max(queuePeak,queue.size());cv.notify_one();
 };
 auto floatArray=[](const std::vector<float>& v){std::ostringstream o;o<<std::setprecision(9)<<'[';for(size_t i=0;i<v.size();++i){if(i)o<<',';o<<v[i];}o<<']';return o.str();};

 std::thread worker([&](){@autoreleasepool{
  bool deviceFailed=false;
  for(;;){
   std::vector<Job> group;
   {std::unique_lock<std::mutex> lock(queueMutex);cv.wait(lock,[&]{return done||!queue.empty();});if(queue.empty()&&done)break;
    std::set<std::string> sessionsInBatch;
    while(!queue.empty()&&group.size()<maxBatch){
     const Job& front=queue.front();
     if(front.kind==Kind::Append&&sessionsInBatch.count(front.sessionId))break; // exact recurrence ordering
     group.push_back(std::move(queue.front()));queue.pop_front();
     if(group.back().kind==Kind::Append)sessionsInBatch.insert(group.back().sessionId);
    }}
   auto start=Clock::now();for(auto& req:group)waits.push_back(millis(start-req.accepted));
   if(deviceFailed){for(auto& req:group){emit("{\"type\":\"failure\",\"id\":"+esc(req.id)+",\"reason\":\"device_failed\"}");++failed;{std::lock_guard<std::mutex> lk(queueMutex);--inflight;}drainCv.notify_all();}continue;}
   for(Job& job:group){
    struct Guard{size_t& n;std::mutex& m;std::condition_variable& c;~Guard(){{std::lock_guard<std::mutex> lk(m);--n;}c.notify_all();}} guard{inflight,queueMutex,drainCv};
    auto jobStart=Clock::now();
    try{
     if(job.kind==Kind::Vector){
      auto* in=(float*)a.contents;std::copy(job.payload.begin(),job.payload.end(),in);
      uint32_t dims[3]={1,64,32};
      auto cmd=[ctx.queue commandBuffer];auto enc=[cmd computeCommandEncoder];
      [enc setComputePipelineState:fusedPipeline];[enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:b offset:0 atIndex:1];
      [enc setBuffer:bias offset:0 atIndex:2];[enc setBuffer:y offset:0 atIndex:3];
      [enc setBytes:dims length:sizeof(dims) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
      [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
      if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("command_failed");
      double gpuMs=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.;if(gpuMs<=0)throw std::runtime_error("gpu_timestamp_unavailable");gpuSamples.push_back(gpuMs);
      std::array<float,32> out;std::copy_n((float*)y.contents,32,out.begin());
      if(verify){for(size_t n=0;n<32;++n){double ref=model.bias[n];for(size_t k=0;k<64;++k)ref+=double(job.payload[k])*model.b[k*32+n];ref=std::max(0.,ref);maxError=std::max(maxError,std::abs(double(out[n])-ref)/(1+std::abs(ref)));}}
      auto end=Clock::now();latency.push_back(millis(end-job.accepted));++completed;++vectorAccepted;
      if(!summaryOnly){std::ostringstream line;line<<std::setprecision(9)<<"{\"type\":\"result\",\"id\":"<<esc(job.id)<<",\"status\":\"completed\",\"latencyMs\":"<<latency.back()<<",\"queueWaitMs\":"<<millis(jobStart-job.accepted)<<",\"output\":"<<floatArray(std::vector<float>(out.begin(),out.end()))<<"}";emit(line.str());}
     }else{
      // Resolve the visible window and its metadata through the shared portable semantics.
      std::vector<float> windowInputs;size_t startIndex=0,dropped=0,window=0,segment=0;bool truncated=false,oneShot=job.kind==Kind::OneShot;
      if(oneShot){
       OneShotOutcome oo;RejectReason r=runOneShot(seqModel,job.payload,job.limit,job.truncate,oo);
       if(r!=RejectReason::None){reject(job.id,reasonText(r));continue;}
       windowInputs.assign(job.payload.begin()+oo.dropped*K,job.payload.end());
       startIndex=oo.start;dropped=oo.dropped;truncated=oo.truncated;window=oo.outputs.size()/H;segment=window;
      }else{
       std::lock_guard<std::mutex> lk(queueMutex);
       auto it=sessions.find(job.sessionId);
       if(it==sessions.end()){sessions.emplace(job.sessionId,SessionState(job.sessionId,job.limit));it=sessions.find(job.sessionId);}
       else if(it->second.limit!=job.limit){reject(job.id,reasonText(RejectReason::LimitMismatch));continue;}
       SegmentPlan plan;RejectReason r=appendSegment(it->second,job.payload,job.truncate,plan);
       if(r!=RejectReason::None){reject(job.id,reasonText(r));continue;}
       windowInputs=it->second.history;startIndex=plan.start;dropped=plan.dropped;truncated=it->second.everTruncated||plan.truncated;window=plan.window;segment=plan.segment;
      }
      const size_t positions=windowInputs.size()/K;
      std::copy(windowInputs.begin(),windowInputs.end(),(float*)sx.contents);
      uint32_t cdims[3]={(uint32_t)positions,0,0};
      auto cmd=[ctx.queue commandBuffer];auto enc=[cmd computeCommandEncoder];
      [enc setComputePipelineState:causalPipeline];
      [enc setBuffer:sx offset:0 atIndex:0];[enc setBuffer:sw offset:0 atIndex:1];[enc setBuffer:su offset:0 atIndex:2];
      [enc setBuffer:sb offset:0 atIndex:3];[enc setBuffer:sy offset:0 atIndex:4];
      [enc setBytes:cdims length:sizeof(cdims) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(H,1,1)];
      [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
      if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("command_failed");
      double gpuMs=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.;if(gpuMs<=0)throw std::runtime_error("gpu_timestamp_unavailable");gpuSamples.push_back(gpuMs);
      std::vector<float> rows(positions*H);std::copy_n((float*)sy.contents,rows.size(),rows.begin());
      for(float v:rows)if(!std::isfinite(v))throw std::runtime_error("nonfinite_sequence_output");
      if(verify){auto ref=referenceWindow(seqModel,windowInputs.data(),positions);for(size_t i=0;i<rows.size();++i)maxError=std::max(maxError,std::abs(double(rows[i])-ref[i])/(1+std::abs(ref[i])));}
      {std::lock_guard<std::mutex> lk(queueMutex);
       size_t sessionBytes=0;for(auto& kv:sessions)sessionBytes+=sessionWorkingSetBytes(kv.second);
       logicalPeak=std::max(logicalPeak,modelWorkingSetBytes()+sessionBytes+positions*(K+H)*4);}
      sampledDevicePeak=std::max(sampledDevicePeak,(size_t)ctx.device.currentAllocatedSize);
      {std::lock_guard<std::mutex> sl(storeMutex);storedSequences.push_back({job.id,rows,truncated});}
      auto end=Clock::now();latency.push_back(millis(end-job.accepted));++completed;++seqAccepted;
      if(!summaryOnly){std::ostringstream line;line<<std::setprecision(9)
       <<"{\"type\":\"sequence_result\",\"id\":"<<esc(job.id)<<",\"status\":\"completed\",\"latencyMs\":"<<latency.back()
       <<",\"queueWaitMs\":"<<millis(jobStart-job.accepted)<<",\"contextStart\":"<<startIndex
       <<",\"positions\":"<<positions<<",\"segmentPositions\":"<<segment<<",\"contextWindow\":"<<window
       <<",\"droppedPositions\":"<<dropped<<",\"truncated\":"<<(truncated?"true":"false")<<",\"oneShot\":"<<(oneShot?"true":"false")
       <<",\"output\":"<<floatArray(rows)<<"}";emit(line.str());}
     }
    }catch(const std::exception& e){deviceFailed=true;emit("{\"type\":\"failure\",\"id\":"+esc(job.id)+",\"reason\":\""+e.what()+"\"}");++failed;}
   }
   ++batches;batchSizes.push_back(group.size());
  }}
 });

 auto measurementStart=Clock::now();
 if(mode=="replay"&&(trace=="burst"||trace=="sparse")){
  size_t count=trace=="burst"?128:20;double step=trace=="burst"?.025:1.0;auto origin=Clock::now();
  for(size_t i=0;i<count;++i){std::this_thread::sleep_until(origin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(i*step)));
   Job j;j.kind=Kind::Vector;j.id="r"+std::to_string(i);j.payload.resize(64);for(size_t k=0;k<64;++k)j.payload[k]=float(int((i*17+k*13)%101)-50)/50.f;enqueue(std::move(j));}
 }else if(mode=="replay"){
  // Causal semantic load, mirroring the portable service's interleaved spec.
  struct Spec{size_t seqId,len;bool split;std::string session;size_t limit;bool truncate;};
  std::vector<Spec> specs={{0,9,true,"sess-a",DEFAULT_MAX_CONTEXT,false},{1,4,false,"",DEFAULT_MAX_CONTEXT,false},
                           {2,12,true,"sess-b",DEFAULT_MAX_CONTEXT,false},{3,2,false,"",DEFAULT_MAX_CONTEXT,false},
                           {4,130,true,"sess-c",128,true}};
  std::map<size_t,std::vector<float>> expected;
  for(auto& sp:specs){std::vector<float> full(sp.len*K);for(size_t t=0;t<sp.len;++t)for(size_t k=0;k<K;++k)full[t*K+k]=replayValue(sp.seqId,t,k);
   size_t drop=sp.len>sp.limit?sp.len-sp.limit:0;expected[sp.seqId]=runWindow(seqModel,full.data()+drop*K,sp.len-drop);}
  std::map<std::string,size_t> sent;size_t nextId=0;bool progress=true;
  while(progress){progress=false;
   for(auto& sp:specs){std::string key=sp.session+":"+std::to_string(sp.seqId);size_t pos=sent[key];if(pos>=sp.len)continue;
    size_t add=sp.split?std::min(size_t(3),sp.len-pos):sp.len-pos;if(!sp.split&&pos>0)continue;
    Job j;j.limit=sp.limit;j.truncate=sp.truncate;j.payload.resize(add*K);
    for(size_t t=0;t<add;++t)for(size_t k=0;k<K;++k)j.payload[t*K+k]=replayValue(sp.seqId,pos+t,k);
    if(!sp.split){j.kind=Kind::OneShot;j.id="whole-"+std::to_string(sp.seqId);}else{j.kind=Kind::Append;j.sessionId=sp.session;j.id="seg-"+std::to_string(sp.seqId)+"-"+std::to_string(nextId++);}
    enqueue(std::move(j));sent[key]=pos+add;progress=true;}}
  {std::unique_lock<std::mutex> lock(queueMutex);drainCv.wait(lock,[&]{return inflight==0;});}
  // Whole-vs-segmented differential: the final response of each split session must equal
  // its whole-arrival one-shot window exactly (zero drift); truncation restarts the
  // retained window from a zero hidden state and is compared against that same window.
  {std::lock_guard<std::mutex> sl(storeMutex);
   std::map<size_t,std::vector<float>> lastWindow;
   for(auto& sr:storedSequences){
    if(sr.id.rfind("whole-",0)==0){size_t sid=size_t(std::stoul(sr.id.substr(6)));
     if(sr.rows!=expected.at(sid))throw std::runtime_error("whole arrival mismatch at seq "+sr.id);
     segmentComparisons+=sr.rows.size()/H;
    }else if(sr.id.rfind("seg-",0)==0){size_t dash=sr.id.rfind('-');size_t sid=size_t(std::stoul(sr.id.substr(4,dash-4)));lastWindow[sid]=sr.rows;}
   }
   for(auto& sp:specs){
    auto& got=lastWindow.at(sp.seqId);const auto& want=expected.at(sp.seqId);
    if(got.size()!=want.size())throw std::runtime_error("segment row count mismatch at seq "+std::to_string(sp.seqId));
    for(size_t i=0;i<want.size();++i){maxSegmentDrift=std::max(maxSegmentDrift,double(std::abs(got[i]-want[i])));++driftPositions;}
    if(got!=want)throw std::runtime_error("segmented arrival mismatch at seq "+std::to_string(sp.seqId));
    segmentComparisons+=want.size()/H;
   }
  }
 }else{
  std::string line;while(std::getline(std::cin,line)){@autoreleasepool{
   NSData* data=[[NSString stringWithUTF8String:line.c_str()] dataUsingEncoding:NSUTF8StringEncoding];
   NSError* err=nil;id obj=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:&err]:nil;
   if(![obj isKindOfClass:[NSDictionary class]]){reject("","invalid_json");continue;}
   id rawId=[obj objectForKey:@"id"];
   if(![rawId isKindOfClass:[NSString class]]){reject("","invalid_request");continue;}
   std::string idText=[rawId UTF8String];
   auto numField=[&](NSString* key,size_t fallback)->size_t{id v=[obj objectForKey:key];if(!v)return fallback;if(![v isKindOfClass:[NSNumber class]])return 0;double d=[v doubleValue];if(d<=0||d!=floor(d))return 0;return size_t(d);};
   auto boolField=[&](NSString* key){id v=[obj objectForKey:key];return [v isKindOfClass:[NSNumber class]]&&[v boolValue];};
   if([obj objectForKey:@"vector"]){
    id rawVector=[obj objectForKey:@"vector"];if(![rawVector isKindOfClass:[NSArray class]]){reject(idText,"invalid_request");continue;}
    Job j;j.kind=Kind::Vector;j.id=idText;for(id v in (NSArray*)rawVector){if(![v isKindOfClass:[NSNumber class]]){j.payload.clear();break;}j.payload.push_back([v floatValue]);}
    enqueue(std::move(j));
   }else if([obj objectForKey:@"sequence"]){
    id rawSeq=[obj objectForKey:@"sequence"];
    if(![rawSeq isKindOfClass:[NSArray class]]){reject(idText,"invalid_request");continue;}
    Job j;j.id=idText;j.limit=numField(@"contextLimit",DEFAULT_MAX_CONTEXT);j.truncate=boolField(@"truncate");bool shapeOk=true;
    for(id row in (NSArray*)rawSeq){if(![row isKindOfClass:[NSArray class]]||[(NSArray*)row count]!=K){shapeOk=false;break;}
     for(id cell in (NSArray*)row){if(![cell isKindOfClass:[NSNumber class]]){shapeOk=false;break;}j.payload.push_back([cell floatValue]);}if(!shapeOk)break;}
    if(!shapeOk){reject(idText,reasonText(RejectReason::BadWidth));continue;}
    id sid=[obj objectForKey:@"sessionId"];
    if([sid isKindOfClass:[NSString class]]&&[(NSString*)sid length]>0){j.kind=Kind::Append;j.sessionId=[sid UTF8String];}else{j.kind=Kind::OneShot;}
    enqueue(std::move(j));
   }else reject(idText,"invalid_request");
  }}
 }
 {std::lock_guard<std::mutex> lock(queueMutex);done=true;}cv.notify_one();worker.join();auto measurementEnd=Clock::now();
 rusage usage;getrusage(RUSAGE_SELF,&usage);
 double durationMs=millis(measurementEnd-measurementStart);unsigned char inputDigestBytes[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(inputDigestBytes,&inputHash);
 double p95=percentile(latency,.95);
 std::ostringstream report;report<<std::setprecision(10)
  <<"{\"type\":\"report\",\"backend\":\"metal\",\"mode\":\""<<mode<<"\",\"trace\":\""<<(mode=="replay"?trace:"stdin")<<"\",\"device\":\""<<[ctx.device.name UTF8String]<<"\",\"seed\":"<<MODEL_SEED
  <<",\"traceVersion\":2,\"modelSha256\":\""<<modelDigest<<"\",\"inputSha256\":\""<<hexDigest(inputDigestBytes)
  <<"\",\"maxBatch\":"<<maxBatch<<",\"queueLimit\":"<<maxQueued<<",\"accepted\":"<<accepted<<",\"rejected\":"<<rejected<<",\"completed\":"<<completed<<",\"failed\":"<<failed
  <<",\"sequenceAccepted\":"<<seqAccepted<<",\"vectorAccepted\":"<<vectorAccepted<<",\"batches\":"<<batches<<",\"maxQueued\":"<<queuePeak
  <<",\"durationMs\":"<<durationMs<<",\"throughputPerSecond\":"<<(durationMs>0?completed*1000./durationMs:0)
  <<",\"p50LatencyMs\":"<<percentile(latency,.5)<<",\"p95LatencyMs\":"<<p95<<",\"p99LatencyMs\":"<<percentile(latency,.99)
  <<",\"p95QueueWaitMs\":"<<percentile(waits,.95)<<",\"p50GpuMs\":"<<percentile(gpuSamples,.5)
  <<",\"verified\":"<<(verify?"true":"false")<<",\"maxScaledError\":";if(verify)report<<maxError;else report<<"null";
 report<<",\"segmentDriftMaxAbs\":"<<maxSegmentDrift<<",\"segmentDriftPositions\":"<<driftPositions<<",\"segmentComparisons\":"<<segmentComparisons
  <<",\"logicalPeakWorkingSetBytes\":"<<logicalPeak
  <<",\"ownedMetalPeakBytes\":"<<ownedMetal<<",\"sampledDevicePeakBytes\":"<<std::max(sampledDevicePeak,(size_t)ctx.device.currentAllocatedSize)
  <<",\"processPeakRssBytes\":"<<usage.ru_maxrss;
 auto appendDoubles=[&](const char* name,const std::vector<double>& values){report<<",\""<<name<<"\":[";for(size_t i=0;i<values.size();++i){if(i)report<<',';report<<values[i];}report<<']';};
 appendDoubles("latencySamplesMs",latency);appendDoubles("queueWaitSamplesMs",waits);appendDoubles("gpuSamplesMs",gpuSamples);
 report<<",\"batchSizes\":[";for(size_t i=0;i<batchSizes.size();++i){if(i)report<<',';report<<batchSizes[i];}report<<"]}";
 emit(report.str());return failed?2:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}}
