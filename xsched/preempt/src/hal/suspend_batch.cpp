#include "xsched/preempt/hal/suspend_batch.h"

#include <mutex>
#include <utility>
#include <vector>

namespace xsched::preempt
{

namespace
{
std::mutex &HooksMutex()
{
    static std::mutex mu;
    return mu;
}

std::vector<std::pair<SuspendBatch::Hook, SuspendBatch::Hook>> &Hooks()
{
    static std::vector<std::pair<SuspendBatch::Hook, SuspendBatch::Hook>> hooks;
    return hooks;
}
} // namespace

void SuspendBatch::Register(Hook begin, Hook end)
{
    std::lock_guard<std::mutex> lk(HooksMutex());
    Hooks().emplace_back(begin, end);
}

void SuspendBatch::Begin()
{
    std::lock_guard<std::mutex> lk(HooksMutex());
    for (auto &h : Hooks()) if (h.first) h.first();
}

void SuspendBatch::End()
{
    std::vector<std::pair<Hook, Hook>> hooks;
    {
        std::lock_guard<std::mutex> lk(HooksMutex());
        hooks = Hooks();
    }
    for (auto &h : hooks) if (h.second) h.second();
}

} // namespace xsched::preempt
