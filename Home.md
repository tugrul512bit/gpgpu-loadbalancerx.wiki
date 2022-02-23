Welcome to the gpgpu-loadbalancerx wiki!

# How To Use Load Balancer X?


## Define a device state class of your own

The class will be required for each GrainOfWork sent to a device to select necessary physical device for the computations & data transmissions.

```C++
class DeviceState
{
public:
	int gpuId; // a cuda program can use this to select a gpu
};
```

## Create a load balancer from class ```LoadBalanceLib::LoadBalancerX```

```C++

```


