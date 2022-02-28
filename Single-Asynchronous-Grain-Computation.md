Sometimes a program gets unknown pattern of workload. By pushing a single grain into load balancer by this method:

```size_t runSingleAsync(GrainOfWork<State, GrainState> grain);```

user enqueues the grain into a relatively less-loaded device (such as a graphics card consuming its own queue quicker than others) asynchronously and any repeated call to it adds new grains to the computational queue concurrently, assuming user defines input/compute/output methods of grain as asynchronous (similar to including cudaMemCpyAsync() function inside).

The method returns id value of dedicated device thread (zero-based). Then this value can be used to wait on the device to synchronize the grain's work:

```size_t syncSingle(size_t id);```

This method blocks and returns the elapsed time (latency of grain's data path from host to device and device to host) which can be mostly hidden when there are multiple grains in-flight by multiple calls to runSingleAsync.

When thousands of grains are computed concurrently in this way, sum of all time (nanoseconds) values returned from all syncSingle method calls can be much higher than user-time to complete whole GPGPU work since each grain latency can be effectively hidden behind other grains' latencies.

Single asynchronous grain computation is more performance-aware per computation step than the batch-computation (LoadBalancerX::run()) but has higher API-overhead and no pipelining option. If a device pauses execution during single-grain async computation, it leaves only N-1 devices to complete other tasks in other queues while run() method can not continue before all devices finish their work.

Each device in this computation mode is given a maximum of 25-element queue length which means total enqueue length of load balancer is ```(number of devices) * 25```. Adding same physical device in load balancer twice can improve kernel/data-copy overlapping behavior and increase total enqueue length but also increases grain resolution that means load-balancer requires hundreds of grains to distribute work efficiently.

**All ```syncSingle(size_t id);``` calls are required to be called in the same order of ``` runSingleAsync(GrainOfWork<State, GrainState> grain);``` calls (FIFO). Otherwise synchronizations are not awaited in proper order and cause undefined behavior.**

## GrainCache

```LoadBalancerLib::GrainCache<typename DeviceState, typename GrainState>``` is a helper class for single-async-grain computation when user grains are required to remember all the device-buffer allocations once they are used again but change the init/input/compute/output/sync methods without creating a new grainstate nor device memory leak on device-side.

Grain cache can re-use a grain only after that grain is synchronized. User is responsible for keeping grain's internal data intact during copying operations within cache and outside of cache.

```C++
    class GrainStateFields
    {
    public:
    	SomeInternalState state;
        ~GrainStateFields()
        {
           // free the memory only once, after the last instance of original object is out of scope
        }
    };

    class GrainState
    {
    public:
    	GrainState():fields(std::make_shared<GrainStateFields>()){}

        // when cache returns a copy of GrainOfWork, both original and the cloned objects point to same GrainState field
        // no memory leak
        // no allocation overhead in re-use
    	std::shared_ptr<GrainStateFields> fields;
    };

LoadBalanceLib::GrainCache<DeviceState, GrainState> cache;

auto reUsedGrain = cache.getGrain(grainId, initLambda, inputLambda, computeLambda, outputLambda, syncLambda);
auto reUsedGrain2 = cache.getGrain(grainId+1, initLambda, inputLambda, computeLambda, outputLambda, syncLambda);

size_t syncId=lb.runSingleAsync( reUsedGrain );
size_t syncId2=lb.runSingleAsync( reUsedGrain2 );

... some CPU work while GPUs compute...

// has to be in same order of runSingleAsync() calls
lb.syncSingle(syncId);
lb.syncSingle(syncId2);
```