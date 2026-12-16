

https://github.com/user-attachments/assets/5d24fb78-d1f8-46e1-a22d-87c29ba79be8









DEMO VIDEOS

1. Local vs. cloud-trained model (33 seconds)
File: outputs_cloud/linkedin_demo_web.mp4
A side-by-side comparison. On the left is the original model running on my laptop at 640px. On the right is a YOLO11m model I fine-tuned on an AWS GPU (g4dn.xlarge, Tesla T4) at 1280px. The cloud model found the ball in 96.6% of frames, up from 28.9%. It ends with the full on-screen stats overlay, showing 29 passes and 41 turnovers.

2. Testing on a clip the model has never seen (10 seconds)
File: outputs/mbappe_goal1_10s_analytics_v3_web.mp4
Mbappé's opening goal for Real Madrid against Arsenal in the Champions League, run locally on my Mac. It shows the ball tracking fixes, goalkeepers and referees separated from the two teams, and live possession and event stats.


RESULTS

Cloud training vs. local baseline (main match clip)
The ball is tiny in wide broadcast shots, so the original model kept losing it. Fine-tuning a bigger model at a higher resolution on AWS fixed most of that:
- Validation accuracy: 0.897 mAP50
- Frames where the ball was detected: 373 -> 1,501 (4x more)
- Ball coverage, including gaps filled in: 28.9% -> 96.6%
- Passes detected: 2 -> 29
- Turnovers detected: 7 -> 41
- Possession: unstable before, a believable 44% / 56% split after

Fixing the ball tracking on new footage (Mbappé clip)
Making the model more sensitive helped it catch the blurry, fast-moving ball, but it also started "seeing" balls in ad boards, pitch markings and spare balls on the sideline. I added four fixes:

1. Ignore anything off the pitch. A grass mask throws out detections in the crowd and on ad boards, but still allows a ball in the air.
2. Follow the real ball, not static objects. The tracker estimates how the camera is panning, drops "balls" that never move relative to the pitch (like the penalty spot), and picks the path that moves most like a real ball near players' feet.
3. No more teleporting trail. The drawn ball trail breaks when the ball goes missing for more than 3 frames or jumps more than 120 pixels, instead of drawing a straight line across the field.
4. Separate goalkeepers and referees. Players whose kit color is too different from their team's are pulled out, so they don't get counted as outfield players.

Before and after these fixes:
- Big ball "jumps" (over 120px): 99 -> 3
- Real ball detected in 57.5% of frames, after removing the false ones
- Possession: 100% / 0% (broken) -> 86% / 14% (realistic)
- Passes and turnovers: 0 and 0 -> 1 and 2
- Tests: 105 -> 115 passing (10 new tests for the ball tracker and filters)
- Player detection per frame: up 24% from the original baseline


WHAT'S NEXT

Right now, the mini-map just scales positions to the screen, so when the camera zooms or pans, player dots drift away from where they really are on the pitch.

The next step is to detect pitch landmarks, like box corners and the center circle, and use them to map every frame onto a real 105m x 68m pitch. That would give accurate positions on the mini-map, real sprint speeds, and pass distances in meters.

CREDITS

Thanks to Roboflow. Their tools, open-source work and sports computer vision tutorials helped a lot while I was building this project.

Training data: the 4-class detector (ball, goalkeeper, player, referee) was fine-tuned on Roboflow's football-players-detection dataset (roboflow-jvuqo/football-players-detection-3zvbc), built from frames of the DFL Bundesliga Data Shootout.
https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc

I also found this video really insightful for getting a deeper understanding of computer vision:
https://www.youtube.com/watch?v=aVJy4O5TOk8
