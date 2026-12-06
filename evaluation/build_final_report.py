"""Builds the final report (.docx) from the saved figures and result tables.

    python evaluation/build_final_report.py Final_report.docx
"""
import csv
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
OUT = sys.argv[1]
FONT = "Calibri"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

normal = doc.styles["Normal"]
normal.font.name, normal.font.size = FONT, Pt(10.5)
rf = normal.element.get_or_add_rPr().find(qn("w:rFonts"))
for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
    rf.set(qn(a), FONT)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.04


def para(text, size=None, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.LEFT, after=None, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    return p


def heading(text):
    p = para(text, size=12, bold=True, after=3, keep=True)
    p.paragraph_format.space_before = Pt(6)


def figure(name, width, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, name), width=Inches(width))
    para(caption, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=9)


def border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    tcPr.append(b)
    for edge, sz in kw.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)


def table(header, rows, widths, caption, size=8.5):
    para(caption, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=3, keep=True)
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for r, row in enumerate([header] + rows):
        for c, text in enumerate(row):
            cell = t.cell(r, c)
            cell.width = Inches(widths[c])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = r < len(rows)
            run = p.add_run(text)
            run.font.size = Pt(size)
            run.bold = r == 0
            if r == 0:
                border(cell, top=8, bottom=4)
            if r == len(rows):
                border(cell, bottom=8)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def read_csv(name):
    rows = list(csv.reader(open(os.path.join(FIG, name))))
    return rows[0], rows[1:]


# ------------------------------------------------------------------------------------------ title
para("Learning Simple Controllers for Mixed-Autonomy Traffic", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para("Senpeng Lin, Shengtao Shen", align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para("2.156 Final Project Report", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)

# ------------------------------------------------------------------------------------------ 1
heading("1. Problem and question")
para("Stop-and-go waves can form on a road with no accident and no bottleneck. Small differences in how human drivers "
     "follow each other grow along a dense line of cars until vehicles stop. Sugiyama et al. showed this with 22 real cars "
     "on a ring track [1], and Stern et al. showed in a field test that one well-controlled car in such a ring can remove "
     "the wave [2]. Later work trained this controller with deep reinforcement learning (RL) [6, 7].")
para("We asked three questions. First, can a few automated vehicles (AVs), using only what they can measure themselves, "
     "remove these waves? Second, is deep RL needed for this, or does a simple controller tuned by a black-box optimizer "
     "work as well? Third, when the gains are small, is the limit the complexity of the controller or the information it "
     "has? These questions come directly from the mid-term feedback, which asked us to compare against simple "
     "controllers tuned with Bayesian optimization or CMA-ES and controllers from the literature, to repeat training, and "
     "to define success metrics.")

# ------------------------------------------------------------------------------------------ 2
heading("2. How our approach differs from earlier work")
para("Earlier deep-RL work on this ring [6] and on merge networks [7] trains one neural-network policy and compares it with "
     "human drivers. We make three changes. (i) Every learned controller is compared with simple controllers that use "
     "exactly the same observations, actuator and safety filter, including two published controllers [2] and a 6-parameter "
     "linear rule tuned with CMA-ES. (ii) Every method is trained or tuned several times and evaluated on held-out test "
     "seeds, so we report how often a method succeeds, not its best run. (iii) We test every controller, without "
     "re-tuning, under conditions that the training did not include: actuation delay, sensor noise, heterogeneous drivers "
     "and a weaker vehicle, and we then tune for the worst of these conditions, an idea we took from the course challenge "
     "problem in which one design has to pass several different courses.")

# ------------------------------------------------------------------------------------------ 3
heading("3. Simulation and methods")
para("We wrote two simulators in Python with the Gymnasium interface. Human drivers follow the Intelligent Driver Model "
     "(IDM) [3] (desired speed 30 m/s, time headway 1 s, maximum acceleration 1 m/s², comfortable braking 1.5 m/s², "
     "minimum gap 2 m) with Gaussian acceleration noise of 0.2 m/s², time step 0.1 s. The ring road follows Flow [6]: 22 "
     "vehicles of 5 m on a single-lane ring of 210 to 290 m (76 to 105 vehicles/km). Starting from uniform spacing, the "
     "noise grows into a stop-and-go wave within about 350 s; on a 260 m ring human drivers then average 3.3 m/s instead "
     "of the 4.8 m/s of uniform flow. The on-ramp road is an 800 m single-lane road with a merge at 600 m, loosely based on "
     "[7]: 2000 vehicles/h enter the main road and 400 vehicles/h the ramp, and every 10th main-road vehicle is an AV. "
     "With human drivers only, the merge breaks down after about 350 s and a queue grows back to the entrance (Fig. 4a).")
para("All AV controllers decide a target speed every 0.5 s. A proportional controller turns it into an acceleration "
     "between -1.5 and 1 m/s², and a safety filter limits the speed so that the AV can always stop behind its leader. "
     "The local observation has five values: own speed, gap and speed difference to the leader, and 30 s running averages "
     "of own speed and gap. The merge-aware observation adds two: the distance to the merge point and whether a vehicle "
     "is waiting on the ramp, information a roadside unit could broadcast. We compare:")
for b in ["Human drivers only, and two published controllers, PI with saturation and FollowerStopper [2], with the "
          "constants of the Flow implementation.",
          "PPO [4, 5] with a 2x32 neural network (about 1,300 weights), 3 million decisions per run, reward = mean speed "
          "of all vehicles minus penalties on acceleration and on the spread of vehicle speeds.",
          "A linear rule: target speed = a weighted sum of the observations (6 weights, or 8 with merge information), "
          "tuned with CMA-ES on the same simulator, using 3,200 to 46,080 simulated episodes per tuning run."]:
    p = para("- " + b, after=2)
    p.paragraph_format.left_indent = Inches(0.25)
para("Success metrics. The wave counts as removed when the standard deviation of vehicle speeds, averaged over 10 s, "
     "falls below 0.5 m/s and stays there until the end of the 300 s control period, with at least 30 s to spare. "
     "Dissipation time is when this happens. Recovery speed is the mean speed in the first 100 s after the AV takes over, "
     "and final speed the mean over the last 100 s. On the ramp, throughput is the number of vehicles leaving the road per "
     "hour. Comfort is the RMS acceleration of all vehicles. We also report how often the safety filter changes the AV's "
     "command. Rings use 10 test seeds per length; the ramp uses 10 test seeds per condition. Training and tuning use "
     "different seeds.").paragraph_format.space_before = Pt(3)

# ------------------------------------------------------------------------------------------ 4
heading("4. Results")
para("Ring road: a tuned linear rule beats deep RL.", bold=True, after=2, keep=True)
para("All three CMA-ES runs of the 6-weight linear rule removed the wave in 100% of test runs at every density, including "
     "the crowded rings of 210 to 240 m (Fig. 1). PPO removed it only on the less crowded rings: on rings of 240 m and "
     "shorter, none of the 5 PPO runs ever removed the wave, and at 250 to 260 m the result depended on the training seed. "
     "The published PI controller removed the wave in 60 to 100% of runs. Table 1 shows that the linear rule is also "
     "faster during recovery and that PPO leans on the safety filter on crowded rings (38% of its steps), which means it "
     "did not learn to slow down by itself. We also warm-started PPO from the linear rule by imitation and then continued "
     "RL training. After imitation it matched the rule; after further RL training none of the three runs improved on it, "
     "and two of them lost the ability to remove the wave at some densities (73% of runs on both crowded and less "
     "crowded rings, against 100% for the rule).")
figure("fig1_ring_comparison.png", 6.4,
       "Figure 1. Ring road, 10 test seeds per density. Lines are means over training or tuning runs, bands show the range "
       "between runs. Grey band: densities used in training. Density increases to the left.")
head, rows = read_csv("metrics_ring.csv")
keep_rows = [r for r in rows if r[1] != "n/a"]
short = [[r[0], r[1], r[2], r[3], r[4], r[6], r[7], r[9], r[12]] for r in keep_rows]
table(["Controller", "Wave removed", "Dissip. time (s)", "Recovery speed", "Final speed", "Safety filter",
       "Wave removed", "Recovery speed", "Safety filter"],
      short, [2.0, 0.55, 0.6, 0.6, 0.55, 0.55, 0.55, 0.6, 0.5],
      "Table 1. Ring road, nominal conditions. Columns 2-6: crowded rings (210-240 m); columns 7-9: less crowded rings "
      "(260-290 m). Speeds in m/s.", size=7.5)

para("Realistic conditions: the learned rule holds up.", bold=True, after=2, keep=True)
para("We then tested every controller, without re-tuning, with a command delay of 0.5 or 1.0 s, sensor noise "
     "(0.3 m/s on speeds, 1 m on the gap), drivers whose headway and acceleration vary by ±25%, a weaker AV (0.5 m/s² "
     "acceleration, 3 m/s² braking), and all of these together. Counting each condition and ring length as one test, as "
     "in the challenge problem, the linear rule passed 28 of 28 tests (wave removed in at least 8 of 10 seeds), PI with "
     "saturation passed 21, and PPO 7 to 14 (Fig. 2a). The local linear rule on the ramp was less robust: with a weaker "
     "AV, two of three tuned rules collapsed below human drivers (Fig. 2b), because they had been tuned for an AV that "
     "can brake hard.")
figure("fig2_realism.png", 6.4,
       "Figure 2. Controllers tuned for nominal conditions, tested under realistic conditions without re-tuning. "
       "(a) Ring: share of 40 runs (4 densities x 10 seeds) in which the wave is removed. (b) On-ramp road: throughput, "
       "mean and range over tuning runs.")

para("On-ramp road: information matters more than model complexity.", bold=True, after=2, keep=True)
para("With only local information, every method raised throughput by just 3 to 4% (Table 2). PPO reached the same level, "
     "as did a controller that simply aims for 20 m/s, so local information adds little here. Giving the AVs the two "
     "merge values raised throughput by about 10% and cut the mean travel time from 83 to about 53 s; a one-hidden-layer "
     "neural network tuned with CMA-ES on the same information was no better than the linear rule, and PPO given the same "
     "information did not learn to use it (2038 to 2055 vehicles/h). Tuning for the worst of five realistic conditions "
     "(robust CMA-ES) gave the best controller in every condition, including nominal: 2182 to 2226 vehicles/h and 45 to "
     "48 s travel time over three tuning runs, with no collisions. In all three robust rules the weights on both merge values are "
     "negative, so the AVs drive more slowly further upstream and when a vehicle is waiting on the ramp, which leaves "
     "gaps for merging cars. In Fig. 4 the queue stays shorter and clears after about 1000 s.")
head, rows = read_csv("metrics_ramp.csv")
table(["Controller", "Throughput (veh/h)", "Travel time (s)", "Mean speed (m/s)", "Time < 5 m/s", "RMS accel.",
       "Safety filter", "Collisions"],
      rows, [2.2, 0.65, 0.6, 0.6, 0.6, 0.55, 0.55, 0.6],
      "Table 2. On-ramp road, 2000 + 400 vehicles/h, 10% AVs, 10 test seeds, nominal conditions.", size=7.5)
figure("fig3_ramp_sweep.png", 6.4,
       "Figure 3. Throughput gain over human drivers on the on-ramp road, for other demands and AV shares than the "
       "tuning case (2000 + 400 veh/h, 10% AVs). Bars: mean over tuning runs; whiskers: range. No re-tuning.")
para("These gains carry over to other demands and AV shares without re-tuning (Fig. 3). The merge-aware rule helps most "
     "where congestion is worst: about 16% at 2200 + 400 vehicles/h and 21% with 20% AVs. It gives no extra benefit when "
     "the ramp is light (2000 + 200 vehicles/h), where traffic barely congests, and little with 5% AVs.")
figure("fig4_ramp_spacetime.png", 6.4,
       "Figure 4. Position of every vehicle over time on the on-ramp road (test seed 0). Red: slow or stopped vehicles. "
       "Dashed line: merge point. Black dots in (b): AVs.")

para("Ablations of the PPO design.", bold=True, after=2, keep=True)
para("The mid-term report planned two ablations of the PPO design, each trained three times with the same budget "
     "(Table 1). Letting PPO output the acceleration directly instead of a target speed removed the wave in none of the "
     "test runs, at any density; the policy raised the mean speed on the less crowded rings (5.24 m/s) but left the "
     "oscillations in place. Removing the speed-spread term from the reward, which leaves the reward of [6], removed the "
     "wave in 10% of runs on the less crowded rings and none on the crowded ones, and the safety filter was active in 59% "
     "of steps on crowded rings. So both hand-made design choices were necessary for the partial success of our PPO "
     "agent. The CMA-ES rule needed neither: it uses the same target-speed actuator, and its score has no reward "
     "shaping beyond mean speed and spread.")

# ------------------------------------------------------------------------------------------ 5
heading("5. Discussion and limitations")
para("Why did the simple rule win? On the ring, the behaviour that removes the wave is simple: drive at a steady speed "
     "close to the uniform-flow speed and do not copy the leader's oscillations. A linear function of the running-average "
     "speed and gap can express this, and CMA-ES finds it reliably because the search space has only six dimensions and "
     "each evaluation is a full episode, so it does not suffer from the noisy credit assignment of RL over 600 decisions. "
     "PPO has to discover the same behaviour through a 1,300-weight network, and on crowded rings, where the wave is "
     "strongest, it settled on a policy that relies on the safety filter. On the ramp, the useful behaviour depends on "
     "information that the local observation does not contain: no controller, however complex, can make room for a "
     "merging car it cannot see. Once that information was given, the simplest controller again did as well as the "
     "neural ones.")
para("Our conclusions hold within our set-up. Our PPO is smaller and trained for less time than in [6], without memory, so "
     "a better-tuned RL agent might close the gap. The realism tests perturb our own simulator and are not a comparison "
     "with real traffic data; the IDM and a single-lane road leave out lane changes and real driver behaviour, which "
     "limits how far the numbers transfer to real roads. The merge-aware observation assumes a roadside unit. Results on "
     "the ramp vary strongly between seeds (about ±100 vehicles/h), so with 10 test seeds only differences larger than "
     "that are clear. Several controllers gain part of their throughput by following more closely, which the safety "
     "filter permits; the robust merge-aware rule has the lowest safety-filter use among the ramp controllers that "
     "improve on human drivers (20% of steps).")
para("Future work: multi-lane roads with lane changes, comparing CMA-ES with Bayesian optimization at the same simulation "
     "budget, a recurrent RL policy with longer training as in [6], and a check against measured trajectory data.")

# ------------------------------------------------------------------------------------------ 6
heading("6. Conclusion")
para("A few automated vehicles can reduce stop-and-go traffic. In our experiments, what made the difference was letting "
     "an optimizer learn a simple rule and giving the vehicles the right information, not complex deep reinforcement "
     "learning. A 6-weight rule tuned with CMA-ES removed the ring-road wave in every test, under every realistic "
     "condition we tried, and with merge information and tuning for the worst case it raised on-ramp throughput by 11 to "
     "13% and nearly halved travel time.")

heading("References")
for r in [
    "[1] Y. Sugiyama et al., \"Traffic jams without bottlenecks: experimental evidence for the physical mechanism of the formation of a jam,\" New J. Phys. 10, 033001, 2008.",
    "[2] R. E. Stern et al., \"Dissipation of stop-and-go waves via control of autonomous vehicles: field experiments,\" Transp. Res. Part C 89, 205-221, 2018.",
    "[3] M. Treiber, A. Hennecke, D. Helbing, \"Congested traffic states in empirical observations and microscopic simulations,\" Phys. Rev. E 62, 1805-1824, 2000.",
    "[4] J. Schulman et al., \"Proximal policy optimization algorithms,\" arXiv:1707.06347, 2017.",
    "[5] A. Raffin et al., \"Stable-Baselines3: reliable reinforcement learning implementations,\" J. Mach. Learn. Res. 22(268), 2021.",
    "[6] C. Wu et al., \"Flow: a modular learning framework for mixed autonomy traffic,\" IEEE Trans. Robot. 38(2), 1270-1286, 2022.",
    "[7] A. R. Kreidieh, C. Wu, A. M. Bayen, \"Dissipating stop-and-go waves in closed and open networks via deep reinforcement learning,\" IEEE ITSC, 1475-1480, 2018.",
    "[8] N. Hansen, \"The CMA evolution strategy: a tutorial,\" arXiv:1604.00772, 2016.",
]:
    para(r, size=9, after=1)
para("Code, models and the commands that reproduce every figure and table: github.com/Azulene3664/2.156-Final-Traffic-Simulation "
     "(see EXPERIMENTS.md).", size=9, after=0).paragraph_format.space_before = Pt(6)

doc.core_properties.title = "Learning Simple Controllers for Mixed-Autonomy Traffic"
doc.core_properties.author = "Senpeng Lin, Shengtao Shen"
doc.core_properties.comments = ""
doc.save(OUT)
print("saved", OUT)
