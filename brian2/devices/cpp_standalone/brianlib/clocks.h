#ifndef _BRIAN_CLOCKS_H
#define _BRIAN_CLOCKS_H
#include<stddef.h>
#include<algorithm>
#include<brianlib/stdint_compat.h>
#include<math.h>

namespace {
	inline int64_t fround(double x)
	{
		return (int64_t)(x+0.5);
	};
};

class BaseClock
{
public:
	int64_t *timestep;
	double *t;
	double *t_start;
	double *t_end;
	virtual void tick() = 0;
	virtual void set_interval(double start, double end) = 0;
	inline bool running() { return timestep[0]<i_end; };
protected:
	int64_t i_end;
};

class Clock : public BaseClock
{
public:
	double epsilon;
	double *dt;
	Clock(double _epsilon=1e-14) : epsilon(_epsilon) { i_end = 0;};
    inline void tick()
    {
        timestep[0] += 1;
        t[0] = timestep[0] * dt[0];
    }
	void set_interval(double start, double end)
	{
        int64_t i_start = fround(start/dt[0]);
        double rounded_start = i_start*dt[0];
        if(rounded_start==start || fabs(rounded_start-start)<=epsilon*fabs(rounded_start))
        {
            timestep[0] = i_start;
        } else
        {
            timestep[0] = (int64_t)ceil(start/dt[0]);
        }
        i_end = fround(end/dt[0]);
        double rounded_end = i_end*dt[0];
        if(!(rounded_end==end || fabs(rounded_end-end)<=epsilon*fabs(rounded_end)))
        {
            i_end = (int64_t)ceil(end/dt[0]);
        }
        t_start[0] = timestep[0]*dt[0];
        t_end[0] = i_end*dt[0];
	}
};

class EventClock : public BaseClock
{
public:
	double *times;
    size_t n_times;

	EventClock() { i_end = 0;};
    inline void tick()
    {
       timestep[0] += 1;
       t[0] = times[timestep[0]];
    }
	void set_interval(double start, double end)
	{
        timestep[0] = std::lower_bound(times, times + n_times, start) - times;
        t[0] = times[timestep[0]];
        t_start[0] = times[timestep[0]];
        t_end[0] = end;
        i_end = std::lower_bound(times, times + n_times, end) - times;
	}
};

#endif
