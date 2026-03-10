from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
import os, joblib, json, random

app = FastAPI()

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models ───────────────────────────────────────────────────────────────
BASE           = os.path.dirname(__file__)
cycle_model    = joblib.load(os.path.join(BASE, "model.joblib"))
mood_model     = joblib.load(os.path.join(BASE, "mood_model.joblib"))
symptom_models = joblib.load(os.path.join(BASE, "symptom_models.joblib"))

with open(os.path.join(BASE, "model_meta.json")) as f:
    meta = json.load(f)

MOOD_FEATURES  = meta["features"]
PHASE_MAP      = meta["phase_map"]
CYCLE_FEATURES = [
    "CycleLength_lag1", "CycleLength_lag2", "CycleLength_lag3",
    "Avg_Last3Cycles", "Cycle_Variability",
    "Age", "BMI", "Weight", "Height", "LengthofMenses",
]

# ═════════════════════════════════════════════════════════════════════════════
# NOTIFICATION MESSAGES
# ═════════════════════════════════════════════════════════════════════════════

SYMPTOM_NOTIFICATIONS = {
    "Cramps": [
        "Your cramps might get heavier today, remember to rest and hydrate!",
        "Take it easy today — a warm compress can soothe those cramps.",
        "Gentle stretches could ease your cramps. Take a moment for yourself!",
        "Don't forget to drink water — it helps with cramps.",
        "Rest is your superpower today against cramps!",
        "Cramps are temporary; you're doing great.",
        "Cozy up and relax, your body needs care.",
        "A little self-care can make cramps feel lighter.",
        "Warm tea + a comfy blanket = cramps relief combo!",
        "Pace yourself today — cramps can be tiring.",
        "Deep breaths can ease tension in your stomach.",
        "Gentle yoga can help ease cramps, try a few poses.",
        "Listen to your body and take a break if needed.",
        "Heat therapy works wonders — a warm pad can help!",
        "Cramps are tough, but your strength is tougher.",
        "Hydrate often, even if you don't feel like it.",
        "Resting today isn't lazy, it's necessary.",
        "Treat yourself kindly — cramps are your body's signal.",
        "Your favorite snack (healthy!) can lift your mood and soothe cramps.",
        "Short walks can sometimes ease cramps — move gently if possible.",
        "Remember, this phase will pass. You've got this!",
        "Take slow, deep breaths and let your body relax.",
        "A little music or meditation can ease discomfort.",
        "You deserve comfort — wrap up in something cozy!",
        "Gentle movement can help — try stretching carefully.",
        "Be patient with yourself; cramps can be unpredictable.",
        "Sip warm fluids; your body will thank you.",
        "Avoid heavy tasks today; your body needs rest.",
        "Relaxation is a remedy — take a soothing bath if you can.",
        "Cramp care tip: warmth + calm + kindness to yourself.",
    ],
    "Bloating": [
        "Feeling bloated? Try some gentle stretches.",
        "Sip water slowly — it helps ease bloating.",
        "Light movement can help your stomach feel better.",
        "Bloating is temporary — your body knows what to do.",
        "A warm drink can calm bloating discomfort.",
        "Gentle yoga or breathing can help release gas.",
        "Avoid heavy meals for now — your body will thank you.",
        "Listen to your body; rest if needed.",
        "Herbal teas may ease bloating — try peppermint or chamomile.",
        "Short walks after meals help reduce bloating.",
        "Focus on gentle, nourishing foods today.",
        "Bloating comes and goes — be kind to yourself.",
        "A warm compress on your belly can be soothing.",
        "Relaxing music + deep breathing = bloating relief.",
        "Avoid salty foods today; hydration helps.",
        "Sit upright after meals; it helps digestion.",
        "Take deep breaths — tension can worsen bloating.",
        "Eat slowly; your tummy will appreciate it.",
        "Light stretching can help release trapped gas.",
        "Remember, bloating is temporary — you're okay.",
        "Herbal teas can be a friend today.",
        "Avoid carbonated drinks; they can increase bloating.",
        "Gentle belly massage may ease discomfort.",
        "Rest when you need to — bloating can drain energy.",
        "Warm baths help relax your belly muscles.",
        "Focus on comfort, not productivity today.",
        "Hydration is key — sip water consistently.",
        "Breathe, relax, and let your body settle.",
        "Small meals are better than heavy ones today.",
        "You're handling bloating like a champ — gentle care helps!",
    ],
    "HeavyFlow": [
        "Heavy flow today? Keep extra pads/tampons ready.",
        "Stay hydrated — heavy flow can dehydrate you.",
        "Rest when possible; heavy flow can drain energy.",
        "Warm compresses can ease cramps with your flow.",
        "Light movement is fine, but listen to your body.",
        "Eat iron-rich foods to replenish lost nutrients.",
        "Remember, heavy flow is temporary — take care of yourself.",
        "Keep comfy clothes nearby — comfort is key.",
        "Gentle stretches may relieve tension.",
        "Self-care tip: cozy blanket + warm tea = bliss.",
        "Track your flow for better insights tomorrow.",
        "Avoid overexertion — energy is precious today.",
        "Light walks are fine if you feel up to it.",
        "Rest + hydration = your best defense today.",
        "Snack on iron-rich foods like nuts or spinach.",
        "Keep a spare change of clothes handy — safety first!",
        "Accept help if offered — you deserve support.",
        "Avoid caffeine if it worsens cramps.",
        "Gentle breathing exercises ease discomfort.",
        "Heavy flow isn't a weakness — you're strong.",
        "Pamper yourself — warm baths can soothe cramps.",
        "Keep track of your pads — don't let them overwhelm you.",
        "Use your energy wisely — it's okay to slow down.",
        "Stay hydrated and replenish electrolytes.",
        "Remember, this too shall pass — your cycle is normal.",
        "Cozy socks + rest = comfort during heavy flow.",
        "Avoid salty foods to reduce water retention.",
        "Focus on your comfort today, not productivity.",
        "A short nap can work wonders.",
        "You're managing heavy flow like a pro — keep caring for yourself!",
    ],
    "BackPain": [
        "Take breaks often; your back needs rest today.",
        "Gentle stretches can ease your back discomfort.",
        "Apply a warm compress for instant relief.",
        "Avoid heavy lifting — your back will thank you.",
        "Sit upright and support your back properly.",
        "Light walks help circulation and reduce stiffness.",
        "Deep breathing can help release tension in your back.",
        "Keep your posture in check — small adjustments help.",
        "Cozy up with a pillow to support your lower back.",
        "Rest when needed — pain is your body's signal.",
        "A short warm bath can ease soreness.",
        "Avoid prolonged sitting — stand and stretch.",
        "Massage or gentle pressure may help relax muscles.",
        "Back pain will pass — take care of yourself.",
        "Hydration helps muscles stay flexible.",
        "Gentle yoga can reduce back tension.",
        "Use heat therapy to soothe aching muscles.",
        "Avoid straining today; rest is powerful.",
        "Your back is working hard — treat it kindly.",
        "Short, mindful movements prevent stiffness.",
        "Stretch lightly before standing up.",
        "Focus on comfort — back care matters.",
        "Support your back while sleeping — extra pillow helps.",
        "Avoid sudden twists or bends.",
        "Take slow, deep breaths to relax muscles.",
        "Heat + rest + gentle stretches = relief combo.",
        "Listen to your body and move carefully.",
        "Pamper your back — you deserve care.",
        "Posture check: sit tall and breathe deeply.",
        "Your back pain is temporary — you're strong!",
    ],
    "Cravings": [
        "Feeling cravings? Choose something healthy and tasty!",
        "A small snack can satisfy cravings without guilt.",
        "Cravings are normal — listen to your body.",
        "Hydrate first; sometimes thirst feels like cravings.",
        "Treat yourself mindfully — it's okay to indulge a little.",
        "Try fruits or nuts to satisfy sweet cravings.",
        "Don't ignore cravings; manage them smartly.",
        "Healthy snacks = happy body and mind.",
        "Cravings come and go — you're in control.",
        "A short walk can sometimes curb cravings.",
        "Balance is key — enjoy your food responsibly.",
        "Choose snacks that fuel your body today.",
        "Treat yourself gently — cravings aren't bad.",
        "Eat slowly and enjoy every bite.",
        "Cravings are signals — your body communicates!",
        "Opt for nutritious options first.",
        "Remember, you can enjoy treats without guilt.",
        "Drink warm tea to soothe sweet cravings.",
        "Mindful eating helps reduce impulsive cravings.",
        "Light exercise can distract from sudden cravings.",
        "Cravings are normal — handle them with care.",
        "Snack smart, feel good!",
        "Enjoy flavors that nourish, not just tempt.",
        "Take a pause — sometimes cravings fade naturally.",
        "Healthy treats = comfort + nutrition.",
        "Choose colorful foods to satisfy cravings and energy.",
        "Breathe and snack mindfully — your body will thank you.",
        "Avoid stress eating; try relaxation instead.",
        "Satisfy cravings thoughtfully — you're in charge.",
        "Cravings are temporary — balance is forever.",
    ],
    "JointAche": [
        "Gentle movement can ease joint stiffness.",
        "Apply a warm compress to sore joints.",
        "Avoid overexertion today; rest is key.",
        "Hydrate — water helps joint lubrication.",
        "Light stretching may reduce aches.",
        "Take short walks to maintain flexibility.",
        "Listen to your body and avoid strain.",
        "Massage can soothe joint pain.",
        "Resting is productive — joints need care.",
        "Heat therapy works wonders for aching joints.",
        "Avoid high-impact activities today.",
        "Gentle yoga can relieve joint discomfort.",
        "Your joints are working hard — treat them kindly.",
        "Relaxation + warmth = joint comfort.",
        "Pain is temporary — keep moving gently.",
        "Support sore joints with pillows if needed.",
        "Slow, mindful movements prevent further ache.",
        "Hydration helps reduce inflammation.",
        "Take breaks often — joint care matters.",
        "Massage or gentle pressure may relieve stiffness.",
        "Avoid lifting heavy objects today.",
        "Rest, warmth, and gentle stretches = relief.",
        "Listen carefully to joint signals.",
        "Comfort first — joint care is priority.",
        "Deep breathing relaxes muscles around joints.",
        "Gentle movement is better than total immobility.",
        "Warm baths ease soreness and tension.",
        "Avoid cold exposure — it worsens joint ache.",
        "Support joints while sleeping — comfort matters.",
        "Your joints will thank you for mindful care.",
    ],
    "Headache": [
        "A headache today? Rest in a quiet, dim space if possible.",
        "Hydrate often — dehydration can worsen headaches.",
        "Gentle neck and shoulder stretches can ease tension.",
        "Close your eyes for a few minutes — your mind will thank you.",
        "Avoid screens for a bit — give your brain a break.",
        "Warm or cool compress can help soothe a headache.",
        "Light massage on temples or forehead may relieve pain.",
        "Take slow, deep breaths to ease tension.",
        "Relax and sip a warm drink.",
        "Headaches are temporary — you've got this!",
        "Resting now helps prevent it from worsening.",
        "Avoid loud noises — comfort is key.",
        "A short nap can sometimes clear headaches.",
        "Gentle yoga or breathing exercises can help.",
        "Reduce caffeine if it's triggering your headache.",
        "Focus on calm, not productivity, for now.",
        "Eat light meals — heavy food can worsen headaches.",
        "Fresh air may help ease tension.",
        "Lie down with support for neck and head.",
        "A warm shower can relax muscles and ease pain.",
        "Avoid bright lights if sensitive today.",
        "Meditation or calming music may reduce discomfort.",
        "Massage the base of your skull gently.",
        "Keep hydrated and rest your eyes often.",
        "Light stretching of shoulders can relieve tension.",
        "Take breaks and listen to your body.",
        "Headache relief = rest + hydration + calmness.",
        "Avoid straining your eyes — blink often.",
        "You're handling today — headaches are temporary.",
        "Gentle self-care is the best remedy for headaches.",
    ],
    "Fatigue": [
        "Feeling tired? Take a short, restorative break.",
        "Hydrate — fatigue sometimes signals low energy.",
        "Listen to your body — rest is productive.",
        "A quick walk outside may energize you.",
        "Prioritize tasks; don't overdo it today.",
        "Gentle stretches can boost circulation.",
        "Take deep breaths to refresh your mind.",
        "Avoid heavy meals; small snacks can help.",
        "Resting is okay — your body needs it.",
        "Light music can help lift your energy gently.",
        "Short naps are powerful — recharge yourself.",
        "Fatigue is temporary — take care of your energy.",
        "Avoid multitasking — focus on one thing at a time.",
        "Hydrating often improves alertness.",
        "Cozy comfort + rest = energy revival.",
        "Gentle yoga or movement can fight sluggishness.",
        "Reduce screen time; let your mind rest.",
        "Listen to your body signals — fatigue matters.",
        "Take deep breaths and stretch lightly.",
        "Avoid caffeine overload — small sips are enough.",
        "Your body deserves care — don't push too hard.",
        "Slow down; energy replenishment is priority.",
        "Light snacks like fruits or nuts can help.",
        "Fatigue isn't weakness — it's your body's alert.",
        "Focus on comfort today, not productivity.",
        "A warm bath can relax and refresh you.",
        "Gentle movements help maintain alertness.",
        "Short meditation helps reduce tiredness.",
        "Hydration + light movement = energy boost.",
        "Rest now, feel stronger later — your body thanks you.",
    ],
    "Nausea": [
        "Feeling queasy? Sip water slowly.",
        "Ginger or peppermint tea can calm nausea.",
        "Take slow, deep breaths to ease your stomach.",
        "Rest with your head slightly elevated.",
        "Avoid heavy or greasy foods for now.",
        "Light snacks like crackers can help.",
        "Fresh air may ease queasiness.",
        "Gentle walking may reduce nausea.",
        "Relax and focus on calm breathing.",
        "Nausea is temporary — you're okay.",
        "Avoid strong smells — they may worsen nausea.",
        "Small sips of clear fluids keep you hydrated.",
        "Lie still and close your eyes for a while.",
        "Light distraction, like soft music, may help.",
        "Eat slowly if you feel up to it.",
        "Avoid bending forward quickly — gentle movements only.",
        "Ginger candies can help calm your stomach.",
        "Nausea is a signal — honor your body.",
        "Rest in a quiet space until it passes.",
        "Warm compress on your stomach may soothe discomfort.",
        "Avoid carbonated drinks for now.",
        "Focus on comfort, not productivity.",
        "Take gentle breaths — relax your stomach muscles.",
        "Nausea relief tip: hydration + calm + slow movement.",
        "Small portions help prevent worsening nausea.",
        "Close your eyes and focus on steady breathing.",
        "Sit upright if lying down feels uncomfortable.",
        "Avoid spicy or oily foods until better.",
        "Keep calm — nausea will pass.",
        "You're taking care of yourself — that's what matters.",
    ],
    "BreastTenderness": [
        "Feeling tender? Wear a comfortable, supportive bra today.",
        "Gentle massage or warm compress may ease discomfort.",
        "Avoid tight clothing — comfort is key.",
        "Rest and hydrate — your body is working hard.",
        "Light stretches can help release tension.",
        "Warm showers may soothe tenderness.",
        "Your body deserves gentle care today.",
        "Avoid caffeine if it worsens tenderness.",
        "Soft pillows can provide support when resting.",
        "Take it easy — tenderness is temporary.",
        "Gentle breathing and relaxation help ease discomfort.",
        "Avoid strenuous upper-body exercises.",
        "Cozy clothes + rest = comfort formula.",
        "Tenderness is normal — treat yourself kindly.",
        "Light massage may bring relief.",
        "Track your cycle to anticipate discomfort.",
        "Focus on hydration — water helps tissues.",
        "Avoid harsh soaps or perfumes on sensitive areas.",
        "Your comfort matters — listen to your body.",
        "Heat or cold compress may help reduce soreness.",
        "Gentle yoga can relieve tension in chest and shoulders.",
        "Avoid tight straps — relieve pressure where possible.",
        "Treat yourself gently — tenderness will ease.",
        "Relaxation helps your body heal.",
        "Support your chest when sitting or lying down.",
        "Avoid sudden movements that worsen discomfort.",
        "Take slow breaths and unwind muscles.",
        "A warm bath can soothe your chest and shoulders.",
        "Tenderness is temporary — you're handling it well.",
        "Self-care + comfort = relief from breast tenderness.",
    ],
    "Acne": [
        "Acne flare-up? Keep your face clean and hydrated.",
        "Avoid touching your face — fingers transfer bacteria.",
        "Wash gently; harsh scrubbing may worsen acne.",
        "Hydrate — water supports healthy skin.",
        "Use spot treatments if needed — gentle care works best.",
        "Acne is temporary — you're beautiful regardless.",
        "Avoid heavy makeup until flare-up calms.",
        "Stress can worsen acne — take a deep breath.",
        "Sleep well; skin heals while resting.",
        "Gentle cleansing + hydration = acne relief.",
        "Avoid picking or squeezing pimples.",
        "Eat nourishing foods; skin reflects what you eat.",
        "Keep pillowcases clean — bacteria spread easily.",
        "Avoid harsh skincare products for now.",
        "Short walks + fresh air can improve mood and skin.",
        "Acne is natural — patience is key.",
        "Use sunscreen — gentle protection helps healing.",
        "Wash hands often — prevent new breakouts.",
        "Avoid sugar-heavy snacks today if possible.",
        "Gentle moisturizing helps prevent irritation.",
        "Acne won't last forever — you're handling it well.",
        "Calm mind = calmer skin.",
        "Use lukewarm water for cleansing, not hot.",
        "Avoid stress eating — your skin will thank you.",
        "Track flare-ups for better understanding.",
        "Gentle exfoliation can help if skin allows.",
        "Self-care routine = acne support.",
        "Avoid touching pimples while resting.",
        "Hydrate + gentle care = your skin's best friend.",
        "Acne is temporary; your confidence isn't.",
    ],
    "Insomnia": [
        "Trouble sleeping? Dim lights and relax.",
        "Avoid screens 30 mins before bed.",
        "Gentle stretches can relax your body.",
        "Deep breathing helps calm your mind.",
        "Warm herbal tea may soothe you to sleep.",
        "Avoid heavy meals close to bedtime.",
        "Cozy blankets + calm environment = sleep-friendly.",
        "Write down your thoughts if restless.",
        "Avoid caffeine in the evening.",
        "Relaxing music or nature sounds can help.",
        "Short meditation may prepare your mind for sleep.",
        "Sleep is recovery — don't stress about it.",
        "Gentle yoga or breathing before bed works wonders.",
        "Limit bright lights in your room.",
        "Comfortable pillow + posture = better sleep.",
        "Your body will rest — patience is key.",
        "Avoid worrying about tomorrow — focus on now.",
        "Try visualization — imagine calm, peaceful scenes.",
        "Soft aroma like lavender may help.",
        "Breathe slowly; let tension release.",
        "Insomnia is temporary — rest is coming.",
        "Avoid tossing in bed — gentle movement is better.",
        "Keep room slightly cool for better sleep.",
        "Hydrate earlier in the day, not late.",
        "Gentle stretches can release evening tension.",
        "Cozy comfort = sleep support.",
        "Relaxation first, sleep naturally follows.",
        "Avoid heavy thoughts before bed.",
        "Deep breathing + calm mind = sleep readiness.",
        "You're caring for your rest — that matters most.",
    ],
    "MoodSwings": [
        "Feeling emotional? Take a deep breath and pause.",
        "Your feelings are valid — be gentle with yourself.",
        "Short walks help stabilize mood naturally.",
        "Hydrate and eat well — your body affects your mind.",
        "Journal your thoughts — it helps release emotions.",
        "Listen to music that lifts your spirit.",
        "Mood swings are temporary — you're strong.",
        "Connect with a friend if you feel up to it.",
        "Cozy comfort can calm turbulent emotions.",
        "Gentle movement helps release tension.",
        "Take breaks — emotional energy matters.",
        "Meditation or deep breathing helps stabilize mood.",
        "Avoid overthinking — focus on the present.",
        "Self-care is your ally — pamper yourself.",
        "Talk to someone you trust — sharing helps.",
        "Smile at small joys — it shifts mood naturally.",
        "Mood swings are signals — listen to your body.",
        "Rest when needed — emotional recovery is real.",
        "Drink water — dehydration can worsen mood swings.",
        "Avoid harsh self-criticism today.",
        "Focus on small, positive actions.",
        "Gentle stretching releases stress.",
        "Accept your emotions — they don't define you.",
        "Warm tea or bath can soothe your mind.",
        "Avoid stressful tasks if possible.",
        "Music or art can help release emotions.",
        "Slow breathing helps balance mood.",
        "Humor or light content can lift spirits.",
        "Mood swings pass — your resilience remains.",
        "Be kind to yourself today — emotions are natural.",
    ],
    "Dizziness": [
        "Feeling dizzy? Sit or lie down immediately.",
        "Hydrate — dehydration can cause dizziness.",
        "Stand up slowly; avoid sudden movements.",
        "Rest until the sensation eases.",
        "Light snack may help stabilize blood sugar.",
        "Focus on a fixed point if you feel off balance.",
        "Avoid driving or heavy machinery.",
        "Gentle breathing helps calm dizziness.",
        "Cozy space + rest = safety first.",
        "Avoid bending forward quickly.",
        "Lie down and elevate your legs slightly.",
        "Move slowly — your body needs adjustment.",
        "Fresh air may help clear your head.",
        "Dizziness is temporary — you're okay.",
        "Avoid standing too long without support.",
        "Take it easy today — balance matters.",
        "Hydrate with water or light fluids.",
        "Gentle stretching may help circulation.",
        "Focus on calm and stillness.",
        "Avoid sudden head turns.",
        "Sit quietly until stable.",
        "Avoid alcohol or heavy meals.",
        "Resting is productive — dizziness is a signal.",
        "Short walks can help only if stable.",
        "Listen to your body; don't push yourself.",
        "Keep support nearby — walls or chairs.",
        "Avoid multitasking until stable.",
        "Deep breaths stabilize your inner balance.",
        "Dizziness will pass — take your time.",
        "Your body is communicating — care matters.",
    ],
    "LegCramps": [
        "Stretch gently to ease leg cramps.",
        "Massage the cramped muscle softly.",
        "Hydrate — cramps can worsen with dehydration.",
        "Walk lightly to release tension.",
        "Warm compress helps soothe leg cramps.",
        "Avoid sudden movements that trigger cramps.",
        "Rest with legs elevated if possible.",
        "Stretch calves and thighs gently.",
        "Magnesium-rich snacks may help prevent cramps.",
        "Gentle movement prevents cramps from worsening.",
        "Listen to your body — cramps are signals.",
        "Cozy comfort + warmth = relief.",
        "Light walking or stretching helps circulation.",
        "Leg cramps are temporary — you've got this!",
        "Massage before bed can reduce nighttime cramps.",
        "Stay hydrated throughout the day.",
        "Gentle yoga can ease leg tension.",
        "Avoid standing in one position too long.",
        "Stretch before sleeping to prevent cramps.",
        "Rest when cramps appear — relief follows.",
        "Warm shower can relax leg muscles.",
        "Take breaks if sitting long — move legs gently.",
        "Light stretches throughout the day prevent stiffness.",
        "Cozy socks + gentle massage help comfort legs.",
        "Avoid overexertion — cramps worsen with fatigue.",
        "Massage and slow stretching = quick relief.",
        "Listen to your legs — rest is powerful.",
        "Heat therapy + hydration = leg comfort.",
        "Leg cramps are temporary — your care is permanent.",
        "Gentle self-care helps leg muscles recover faster.",
    ],
    "LowerBackPain": [
        "Apply a warm compress to ease lower back pain.",
        "Gentle stretches can reduce discomfort.",
        "Avoid heavy lifting or bending today.",
        "Sit upright with support for your lower back.",
        "Short walks improve circulation and ease stiffness.",
        "Deep breathing helps relax lower back muscles.",
        "Cozy support pillows may relieve pressure.",
        "Avoid prolonged sitting — stand and stretch occasionally.",
        "Massage gently to ease tension.",
        "Warm bath relaxes muscles and reduces pain.",
        "Rest is productive — your back needs care.",
        "Avoid sudden twists or jerks.",
        "Gentle yoga helps release lower back tension.",
        "Hydration helps maintain muscle flexibility.",
        "Posture check: support lower back while sitting.",
        "Heat therapy + gentle stretches = relief.",
        "Take breaks and move mindfully.",
        "Avoid strenuous exercises for now.",
        "Cozy comfort helps lower back recovery.",
        "Slow, mindful movements prevent worsening pain.",
        "Listen to your body signals — they matter.",
        "Massage or gentle pressure reduces stiffness.",
        "Focus on comfort — your lower back deserves it.",
        "Deep breaths + warmth help muscles relax.",
        "Elevate legs slightly while lying down.",
        "Avoid sleeping on hard surfaces.",
        "Gentle movements throughout the day prevent stiffness.",
        "Posture awareness reduces recurring pain.",
        "Pamper your lower back — self-care works.",
        "Lower back pain is temporary — you're strong and mindful.",
    ],
}

MOOD_NOTIFICATIONS = {
    "happy": [
        "Your smile is contagious — enjoy this happy moment!",
        "Keep spreading joy — your happiness matters.",
        "Take a moment to celebrate little wins today.",
        "Happiness looks great on you — soak it in!",
        "Share your joy — it could brighten someone else's day.",
        "Smile often — happiness is your superpower.",
        "Let this happy energy fuel your day.",
        "Celebrate yourself — you deserve this joy.",
        "Keep doing what makes you happy.",
        "Your mood is radiant — enjoy every moment.",
        "Happiness grows when you share it.",
        "Savor this feeling — it's a gift to yourself.",
        "Let your joy inspire others around you.",
        "Keep this happy energy flowing — dance, sing, smile!",
        "Gratitude amplifies happiness — notice the little things.",
        "You're glowing — let yourself shine.",
        "Happiness is contagious — spread it generously.",
        "Take a moment to breathe in this joy.",
        "Keep your heart light and cheerful today.",
        "Smile at yourself in the mirror — you deserve it.",
        "Happy moments are treasures — cherish them.",
        "Let positivity guide your next steps.",
        "Take a playful break — your happiness matters.",
        "Keep laughing — it's a gift to your soul.",
        "Celebrate today, even the small victories.",
        "Your mood is a beacon — let it shine bright.",
        "Happiness is here — enjoy the ride!",
        "Spread love along with your joy.",
        "Keep your cheerful energy alive — it's magical.",
        "Enjoy your happy moments fully — they are yours.",
    ],
    "calm": [
        "Take a deep breath — enjoy this calm moment.",
        "Your calm energy is a gift to yourself.",
        "Let today's peace guide your actions.",
        "Embrace stillness — your mind and body will thank you.",
        "Keep your calm — it's stronger than stress.",
        "Gentle breathing helps maintain this peaceful state.",
        "Savor this serenity — you deserve it.",
        "Calm moments are your secret power.",
        "Focus on what feels easy and light.",
        "Let peace guide your decisions today.",
        "Stay grounded in this calm energy.",
        "Your inner calm is inspiring — hold onto it.",
        "Breathe slowly — serenity is contagious.",
        "Take mindful pauses — your calm matters.",
        "Let gentle thoughts fill your mind today.",
        "Enjoy the quiet — your soul deserves it.",
        "Keep this peaceful energy flowing throughout your day.",
        "Calm is your superpower — use it wisely.",
        "Cherish this moment of serenity.",
        "Let simplicity and calm lead the way.",
        "Gentle music or nature sounds amplify your peace.",
        "Stay mindful — calm comes from within.",
        "Your calm is contagious — spread it gently.",
        "Keep focusing on what's steady and relaxing.",
        "Enjoy each moment — no rush, no stress.",
        "Let your calm guide your interactions today.",
        "Hold onto this peaceful energy — it's yours.",
        "Take light, mindful steps today.",
        "Your calm is grounding — use it to center yourself.",
        "Keep this serene state — it's your safe space.",
    ],
    "tired": [
        "Feeling tired? Take a well-deserved break.",
        "Rest now — your body and mind need it.",
        "Hydrate — it helps restore energy.",
        "Short naps are powerful — recharge yourself.",
        "Gentle stretches can ease fatigue.",
        "Avoid overexertion — it's okay to slow down.",
        "You've worked hard — allow yourself rest.",
        "Cozy comfort + quiet moments = energy revival.",
        "Listen to your body — fatigue is a signal.",
        "Treat yourself gently — small breaks matter.",
        "Light walks refresh tired minds and bodies.",
        "Deep breathing helps fight fatigue.",
        "Rest is productive — honor your energy.",
        "Slow down — you'll be stronger later.",
        "Avoid multitasking while tired — focus on one thing.",
        "Short pauses can restore your focus.",
        "Gentle hydration helps combat tiredness.",
        "Your body will thank you for resting.",
        "Relaxing music can refresh your mind.",
        "Cozy blanket + tea = perfect tired-day combo.",
        "Fatigue passes — rest helps recovery.",
        "Light stretching improves circulation.",
        "Treat yourself kindly — tiredness isn't weakness.",
        "Avoid caffeine overload; rest is better.",
        "Recharge your energy — small steps work.",
        "Gentle self-care lifts tiredness naturally.",
        "Avoid stress — prioritize calm and rest.",
        "Listen to your fatigue — you're human, it's okay.",
        "Short mindfulness breaks rejuvenate energy.",
        "Rest now, feel stronger later — you've got this.",
    ],
    "irritated": [
        "Feeling irritated? Take a deep breath before reacting.",
        "Step away for a moment — calm your mind.",
        "Your feelings are valid — honor them.",
        "Gentle breathing can ease irritation.",
        "Take a short walk — it helps reset your mood.",
        "Music can shift your energy — choose something soothing.",
        "Sip water — even small things can help.",
        "Pause before responding — patience is powerful.",
        "Stretch lightly to release tension.",
        "Avoid multitasking — focus on calming yourself.",
        "Irritation is temporary — you're in control.",
        "Write down your feelings — release helps.",
        "Cozy comfort can ease tension.",
        "Take slow, mindful breaths — reset your energy.",
        "Gentle self-care reduces irritation naturally.",
        "Avoid harsh words — kindness helps you feel better.",
        "Focus on solutions, not frustration.",
        "Step outside for fresh air — it clears the mind.",
        "Pause and notice your emotions — they will pass.",
        "Short meditation helps regain balance.",
        "Avoid overthinking small annoyances.",
        "Let your body release tension through movement.",
        "Humor or light distractions can ease irritation.",
        "Your feelings matter — acknowledge them calmly.",
        "Deep breaths + short breaks = mood reset.",
        "Avoid dwelling — focus on calm solutions.",
        "Gentle stretches or yoga release tension.",
        "Take time for yourself — it's okay to step back.",
        "Irritation is natural — handle it with care.",
        "You're doing great — tension will fade.",
    ],
    "emotional": [
        "Feeling emotional? Your feelings are valid.",
        "Allow yourself to feel without judgment.",
        "Take deep breaths — let emotions flow gently.",
        "Write down your thoughts — it helps release them.",
        "Cozy comfort can ease emotional tension.",
        "Music or art can help process emotions.",
        "Connect with a friend if you feel up to it.",
        "Resting is productive — emotions need space too.",
        "Gentle walks help clear your mind.",
        "Avoid rushing through feelings — they need time.",
        "Meditation helps bring balance.",
        "Take small breaks if emotions feel heavy.",
        "Your heart is working — honor it.",
        "Crying is natural — let it flow if needed.",
        "Avoid harsh self-criticism — be gentle.",
        "Focus on nurturing yourself today.",
        "Light journaling or notes help process feelings.",
        "Accept your emotions — they don't define you.",
        "Deep breaths bring calm during emotional waves.",
        "Short mindfulness breaks ease intensity.",
        "Emotions pass — your strength remains.",
        "Treat yourself kindly — self-care matters.",
        "Gentle movement releases tension.",
        "Music, tea, or cozy moments help soothe you.",
        "Avoid stressful tasks until you feel steadier.",
        "Embrace stillness to process feelings fully.",
        "Focus on what feels gentle and safe.",
        "Emotional waves are normal — you're okay.",
        "Let kindness guide your actions today.",
        "You're handling emotions well — keep caring for yourself.",
    ],
    "angry": [
        "Feeling angry? Take deep breaths before reacting.",
        "Step back — your calm is stronger than your anger.",
        "Count to ten slowly — give your mind space.",
        "Gentle movement helps release tension.",
        "Writing down your thoughts can help process anger.",
        "Music or quiet time can cool intense emotions.",
        "Avoid impulsive actions — pause first.",
        "Cozy comfort and a short break ease anger.",
        "Focus on solutions, not frustration.",
        "Step outside for fresh air — clear your mind.",
        "Avoid arguing while emotions are high.",
        "Stretch or exercise lightly to release tension.",
        "Deep breathing resets your energy.",
        "Anger is temporary — you're in control.",
        "Speak to someone you trust if you need support.",
        "Let go of small irritations — choose your battles.",
        "Gentle self-care calms your body naturally.",
        "Step away from stressful situations if needed.",
        "Focus on calming thoughts — replace tension with peace.",
        "Mindfulness pauses prevent escalation.",
        "Cozy space + calm = reset your mood.",
        "Avoid caffeine or sugar spikes — they worsen irritability.",
        "Anger is natural — handle it thoughtfully.",
        "Relaxation techniques reduce tension quickly.",
        "Gentle music or breathing restores balance.",
        "Reflect after anger — learn and let go.",
        "Walk or stretch to release physical tension.",
        "Calm actions are stronger than heated reactions.",
        "Focus on breathing and slow, steady steps.",
        "You're managing anger — keep prioritizing calm.",
    ],
    "stressed": [
        "Feeling stressed? Take a slow, deep breath.",
        "Step away for a moment — relax your mind.",
        "Short breaks reduce tension effectively.",
        "Gentle stretching eases physical stress.",
        "Hydrate — stress can dehydrate your body.",
        "Cozy comfort + quiet space = stress relief.",
        "Music or calming sounds soothe your mind.",
        "Avoid overthinking — focus on one task at a time.",
        "Write down thoughts to release mental load.",
        "Mindful breathing reduces stress instantly.",
        "Step outside for fresh air if possible.",
        "Short walks help clear your head.",
        "Focus on what you can control — release the rest.",
        "Gentle yoga or meditation works wonders.",
        "Avoid multitasking — stress grows with overwhelm.",
        "Light snacks can help stabilize energy.",
        "Self-care is your ally — pamper yourself today.",
        "Cozy comfort aids in emotional recovery.",
        "Stress is temporary — take steady steps.",
        "Prioritize tasks and breathe — you've got this.",
        "Let go of perfection — focus on effort.",
        "Gentle movements release physical tension.",
        "Deep breaths + short pauses = calm energy.",
        "Step back from screens — rest your mind.",
        "Avoid negative self-talk — encourage yourself.",
        "Music, tea, or nature breaks restore focus.",
        "Mindfulness reduces tension and stress.",
        "Focus on small victories — they matter.",
        "Cozy and calm surroundings reduce stress naturally.",
        "You're handling stress — patience and self-care help.",
    ],
}

# ═════════════════════════════════════════════════════════════════════════════
# HELPER
# ═════════════════════════════════════════════════════════════════════════════

def get_phase(cycle_day: int, cycle_length: int, period_length: int) -> str:
    ratio = cycle_day / cycle_length
    if cycle_day <= period_length:   return "menstrual"
    elif ratio <= 0.43:              return "follicular"
    elif ratio <= 0.50:              return "ovulation"
    elif ratio <= 0.75:              return "luteal_early"
    else:                            return "luteal_late"

def build_input_df(cycle_day, cycle_length, period_length, age, bmi):
    phase = get_phase(cycle_day, cycle_length, period_length)
    return get_phase(cycle_day, cycle_length, period_length), pd.DataFrame([{
        "CycleDay":     cycle_day,
        "PhaseRatio":   round(cycle_day / cycle_length, 3),
        "PhaseEncoded": PHASE_MAP[phase],
        "CycleLength":  cycle_length,
        "PeriodLength": period_length,
        "Age":          age,
        "BMI":          bmi,
    }])[MOOD_FEATURES]

# ═════════════════════════════════════════════════════════════════════════════
# 1. /predict — Cycle length
# ═════════════════════════════════════════════════════════════════════════════

class CycleRequest(BaseModel):
    CycleLength_lag1: float
    CycleLength_lag2: float
    CycleLength_lag3: float
    Age:              float
    BMI:              float
    Weight_kg:        float
    Height_cm:        float
    LengthofMenses:   float

@app.post("/predict")
def predict_cycle(data: CycleRequest):
    lags = [data.CycleLength_lag1, data.CycleLength_lag2, data.CycleLength_lag3]
    input_df = pd.DataFrame([{
        "CycleLength_lag1":  data.CycleLength_lag1,
        "CycleLength_lag2":  data.CycleLength_lag2,
        "CycleLength_lag3":  data.CycleLength_lag3,
        "Avg_Last3Cycles":   np.mean(lags),
        "Cycle_Variability": np.std(lags, ddof=1),
        "Age":               data.Age,
        "BMI":               data.BMI,
        "Weight":            data.Weight_kg * 2.20462,
        "Height":            data.Height_cm / 2.54,
        "LengthofMenses":    data.LengthofMenses,
    }])[CYCLE_FEATURES]
    prediction = float(np.clip(cycle_model.predict(input_df)[0], 18, 45))
    return {"predicted_cycle_length": round(prediction, 1)}

# ═════════════════════════════════════════════════════════════════════════════
# 2. /predict-mood — ML mood + random notification
# ═════════════════════════════════════════════════════════════════════════════

class MoodRequest(BaseModel):
    CycleDay:     int
    CycleLength:  int
    PeriodLength: int
    Age:          float
    BMI:          float

@app.post("/predict-mood")
def predict_mood(data: MoodRequest):
    phase, input_df = build_input_df(
        data.CycleDay, data.CycleLength, data.PeriodLength, data.Age, data.BMI
    )
    predicted_mood = mood_model.predict(input_df)[0]
    proba          = mood_model.predict_proba(input_df)[0]
    mood_probs     = {cls: round(float(p), 3) for cls, p in zip(mood_model.classes_, proba)}
    notification   = random.choice(MOOD_NOTIFICATIONS.get(predicted_mood, ["Take care of yourself today! 🌸"]))

    return {
        "predicted_mood":  predicted_mood,
        "phase":           phase,
        "cycle_day":       data.CycleDay,
        "probabilities":   mood_probs,
        "notification":    notification,
    }

# ═════════════════════════════════════════════════════════════════════════════
# 3. /predict-symptoms — ML symptoms + random notifications
# ═════════════════════════════════════════════════════════════════════════════

class SymptomRequest(BaseModel):
    CycleDay:     int
    CycleLength:  int
    PeriodLength: int
    Age:          float
    BMI:          float

@app.post("/predict-symptoms")
def predict_symptoms(data: SymptomRequest):
    phase, input_df = build_input_df(
        data.CycleDay, data.CycleLength, data.PeriodLength, data.Age, data.BMI
    )
    predictions = {
        symptom: round(float(np.clip(model.predict(input_df)[0], 0, 10)), 1)
        for symptom, model in symptom_models.items()
    }
    sorted_preds = dict(sorted(predictions.items(), key=lambda x: x[1], reverse=True))

    # Pick notification for the worst symptom
    top_symptom   = list(sorted_preds.keys())[0]
    notification  = random.choice(SYMPTOM_NOTIFICATIONS.get(top_symptom, ["Take care of yourself today! 🌸"]))

    return {
        "phase":        phase,
        "cycle_day":    data.CycleDay,
        "symptoms":     sorted_preds,
        "top_symptom":  top_symptom,
        "notification": notification,
    }

# ═════════════════════════════════════════════════════════════════════════════
# 4. /predict-daily — Everything in one call + notifications (use for push notifs!)
# ═════════════════════════════════════════════════════════════════════════════

class DailyRequest(BaseModel):
    CycleDay:     int
    CycleLength:  int
    PeriodLength: int
    Age:          float
    BMI:          float

@app.post("/predict-daily")
def predict_daily(data: DailyRequest):
    phase, input_df = build_input_df(
        data.CycleDay, data.CycleLength, data.PeriodLength, data.Age, data.BMI
    )

    # Mood
    predicted_mood     = mood_model.predict(input_df)[0]
    proba              = mood_model.predict_proba(input_df)[0]
    mood_probs         = {cls: round(float(p), 3) for cls, p in zip(mood_model.classes_, proba)}
    mood_notification  = random.choice(MOOD_NOTIFICATIONS.get(predicted_mood, ["Take care of yourself! 🌸"]))

    # Symptoms
    symptom_preds = {
        symptom: round(float(np.clip(model.predict(input_df)[0], 0, 10)), 1)
        for symptom, model in symptom_models.items()
    }
    top3 = sorted(symptom_preds.items(), key=lambda x: x[1], reverse=True)[:3]

    # Notification for the worst symptom today
    top_symptom           = top3[0][0]
    symptom_notification  = random.choice(SYMPTOM_NOTIFICATIONS.get(top_symptom, ["Take care of yourself! 🌸"]))

    return {
        "phase":               phase,
        "cycle_day":           data.CycleDay,
        # Mood
        "predicted_mood":      predicted_mood,
        "mood_probabilities":  mood_probs,
        "mood_notification":   mood_notification,
        # Symptoms
        "symptoms":            symptom_preds,
        "top_symptoms":        [{"symptom": s, "severity": v} for s, v in top3],
        "symptom_notification": symptom_notification,
    }
