import math

# Parameters of the throw
v0 = 20.0 # initial speed in m/s
angle_deg = 30.0 # launch angle in degrees
#g = 1.63  # gravitational acceleration in m/s^2
g = 9.8 # gravitational acceleration in m/s^2

# Range of a projectile on level ground: R = v0^2 * sin(2*theta) / g
angle = math.radians(angle_deg)
range_m = v0**2 * math.sin(2 * angle) / g

print(f"Range: {range_m:.2f} m")