"""Lightweight process-memory checkpoints for large mock post-evaluation."""
import resource


def log_post_eval_memory(phase):
    # Linux /proc reports current RSS; ru_maxrss is the process peak in KiB.
    current = 'unavailable'
    try:
        with open('/proc/self/status', encoding='utf-8') as stream:
            for line in stream:
                if line.startswith('VmRSS:'):
                    current = f'{int(line.split()[1]) / 1024:.1f} MiB'
                    break
    except OSError:
        pass
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'[post_eval memory] {phase}: RSS={current}; peak={high / 1024:.1f} MiB', flush=True)
