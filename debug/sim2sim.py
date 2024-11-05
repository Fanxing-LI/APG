from stable_baselines3.ppo.ppo import PPO


CLASS NODE:
 DEF INIT
    path = ""
    model = PPO.load(path)

DEF SUBCRIBE(OBS)
    action = model.predict(obs)

    PUBLISH(ACTION)


# REAL UAV

PUBLISH(OBS)


SUBCRIBE(ACTION)

env = RacingEnv2()

obs=  env.get_obs

model =  ppo.load()

action = model.predict(obs)
env.step(action)

