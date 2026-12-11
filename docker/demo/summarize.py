"""Summarize SLIM-init EuRoC runs: python3 summarize.py <out_dir> <seq> ...  (prints [demo] RESULT line)."""
import os, re, sys, statistics as st

PAPER = {  # Table I (Ours / DRT-l): scale, gravity deg, velocity m/s, pose m
    'V1_01_easy': ((0.100, 3.224, 0.042, 0.048), (0.127, 3.250, 0.058, 0.067)),
    'V1_02_medium': ((0.085, 0.937, 0.084, 0.084), (0.091, 0.914, 0.093, 0.102)),
    'MH_01_easy': ((0.092, 0.944, 0.054, 0.063), (0.120, 0.948, 0.060, 0.071)),
    'V2_01_easy': ((0.104, 1.096, 0.039, 0.041), (0.137, 1.096, 0.052, 0.056)),
}
out, seqs = sys.argv[1], sys.argv[2:]
ok_all, rows = True, []
for seq in seqs:
    for mode in ('slim', 'point'):
        res = os.path.join(out, 'result_' + mode, 'slim_init_%s.txt' % seq)
        log = os.path.join(out, '%s_%s.log' % (mode, seq))
        if not os.path.exists(res):
            continue
        txt = open(res).read()
        g = lambda k: (re.search(r'^%s:\s*([-\d.naif]+)' % k, txt, re.M) or [None, 'nan'])[1]
        times = [float(x) for x in re.findall(r'\[timing\] solve_ms=([\d.]+)', open(log).read())] if os.path.exists(log) else []
        good = len(re.findall(r'^time: \S+ good', txt, re.M))
        allw = int(g('init_windows_ge10')) + int(g('skipped_windows'))  # init_windows_ge10 already counts acc-check fails
        r = dict(seq=seq, mode=mode, windows=allw, evaluated=int(g('evaluated_windows')), acc_fail=int(g('acc_check_fails')),
                 skipped=int(g('skipped_windows')), solver_fail=int(g('solver_failures')), succ=int(g('scale_success_windows')),
                 rate=float(g('init_success_rate')), good=good, scale=float(g('success_scale_rmse')),
                 pose=float(g('success_pose_rmse')), grav=float(g('success_gravity_rmse')), vel=float(g('success_velocity_rmse')),
                 bg=float(g('success_gyro_bias_mean')), t_mean=st.mean(times) if times else float('nan'),
                 t_med=st.median(times) if times else float('nan'))
        rows.append(r)
hdr = '%-13s %-5s %5s %5s %4s %4s %5s %7s %7s %6s %6s %6s %6s %7s %7s %7s' % (
    'seq', 'mode', 'win', 'eval', 'acc', 'skip', 'succ', 'rate%', 'all%', 'scale', 'grav', 'vel', 'pose', 'bg_err%', 'ms_mean', 'ms_med')
print(hdr)
for r in rows:
    print('%-13s %-5s %5d %5d %4d %4d %5d %7.2f %7.2f %6.3f %6.3f %6.3f %6.3f %7.3f %7.2f %7.2f' % (
        r['seq'], r['mode'], r['windows'], r['evaluated'], r['acc_fail'], r['skipped'], r['succ'], r['rate'], 100.0 * r['succ'] / max(r['windows'], 1),
        r['scale'], r['grav'], r['vel'], r['pose'], r['bg'], r['t_mean'], r['t_med']))
print('rate% = success / evaluated windows (driver definition); all% = success / all windows incl. acc-check rejects')
print('paper Table I (Ours | DRT-l) scale/grav/vel/pose:')
for seq in seqs:
    if seq in PAPER:
        print('  %-13s %s | %s' % (seq, PAPER[seq][0], PAPER[seq][1]))
slim = [r for r in rows if r['mode'] == 'slim']
ok = bool(slim) and all(r['succ'] > 0 and r['rate'] > 50 and r['scale'] < 0.3 for r in slim)
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
