# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 16:35:01 2026

@author: pelgr
"""
import matplotlib.pyplot as plt
import numpy as np
from gas_visualizer import GasVisualizer

box_size = 200
radius = 2
mass = 1
N = 300
rng = np.random.default_rng()
max_coord = box_size / 2
dt = 1
speeds = 5

# create starting positions of 100 particles
r = rng.uniform(-max_coord, max_coord, N*2).reshape(N, 2)

# fill the circles on the right side
fill = []
for x in r[:,0]:
    if x < 0:
        fill.append(True)
    elif x > 0:
        fill.append(False)


# create random speeds with the same total speed but different direction
v = np.zeros((N, 2))

for i in range(N):
    v_x = rng.uniform(-speeds,speeds)
    v[i,0] = v_x
    v_y = np.sqrt(speeds**2 - v_x**2)
    
    # flip v_y sign randomly
    plus_minus = int(np.random.uniform(1, 3))
    if plus_minus == 1:
        v_y = -v_y
    v[i,1] = v_y

MSDs = []

def update_simulation():
    '''
    Updates particle simulation periodically

    Returns
    -------
    None
    '''
    resolve_collisions(r, v, radius)
    wall_collisions(r, v, radius, box_size)
    MSDs.append(diffusion(r))
    r[:] += v * dt  
    
def wall_collisions(r, v, radius, box_size):
    '''
    Checks for all particles if collisions with the walls of the box occur and updates particle velocities

    Parameters
    ----------
    r : numpy array
        List of the positions of all particles
    v : numpy array
        List of the velocities of all particles
    radius : int
        Set radius of the particles
    box_size : int
        Size of box in which particles are simulated, with the origin being in the middle of the box

    Returns
    -------
    numpy array
        Returns an updated array of velocities based on collisions with the walls
    '''
    # loop through all positions and flip x/y velocity if the particle clips the box in the x/y direction
    for i, n in enumerate(r):
        if n[0] >= ((max_coord) - radius) or n[0] <= ((-max_coord) + radius):
            v[i, 0] = -v[i, 0]
        if n[1] >= ((max_coord) - radius) or n[1] <= ((-max_coord) + radius):
            v[i, 1] = -v[i, 1]
    return v
    

def resolve_collisions(r, v, radius):
    '''
    Checks for all particles if collisions with other particles occur and updates velocities

    Parameters
    ----------
    r : numpy array
        List of the positions of all particles
    v : numpy array
        List of the velocities of all particles
    radius : int
        Set radius of the particles

    Returns
    -------
    numpy array
        Returns numpy array with updated velocities
    '''
    
    # loop through every combination of particles
    for i, r1 in enumerate(r):
        for j, r2 in enumerate(r):
            if j < i + 1:
                continue
            
            # check if two particles are colliding
            pre_distance = r1 - r2
            distance = np.sqrt(pre_distance[0] ** 2 + pre_distance[1] ** 2)
            if distance <= (2 * radius):
                
                # check if the two particles are moving towards eachother
                if np.dot(pre_distance, (v[i] - v[j])) < 0:
                    v1 = v[i] * 1       # de keer 1 zorgt ervoor dat v1 niet wordt verandert
                    v2 = v[j] * 1       # als v[i] wordt verandert, hetzelfde voor v2 en v[j]
                    v[i] = v1 - (pre_distance * (np.dot((v1 - v2), (pre_distance))) / (distance ** 2))
                    v[j] = v2 + (pre_distance * (np.dot((v2 - v1), (-pre_distance))) / (distance ** 2))
    return v

def diffusion(r):
    '''
    Quantifies and tracks the diffusion of particles

    Parameters
    ----------
    r : numpy array
        List of the positions of all particles
    Returns
    -------
    float
        Returns value used to quantify diffusion of particles
    '''
    left_side = 0
    right_side = 0
    
    # check if filled particle is on right side or left side and count them
    for i, pos in enumerate(r[fill]):
        if pos[0] >= 0:
            right_side += 1 
        else:
            left_side += 1
    
    # measure of distribution between right and left side, 1=perfectly distributed, 0=all particles on 1 side
    MSD_filled = abs( (right_side - left_side) / (right_side + left_side) )
    left_side = 0
    right_side = 0
    
    # same thing for non filled particles
    for i, pos in enumerate(r[~np.array(fill)]):
        if pos[0] >= 0:
            right_side += 1 
        else:
            left_side += 1
    

    MSD_non_filled = abs( (right_side - left_side) / (right_side + left_side) )
    
    # take the average of the distribution of filled and non filled particles and subtract from 1 so 1=maximum diffusion, 0=no diffusion
    MSD = 1 - (MSD_filled + MSD_non_filled) / 2
    return MSD


energies = np.zeros(N)
def total_energy(v, mass, N):
    '''
    Calculates the total energy in the system and the average energy per particle

    Parameters
    ----------
    v : numpy array
        List of the velocities of all particles
    mass : int
        Mass of a single particle 
    N : int
        Amount of particles in system

    Returns
    -------
    float
        Returns the sum of all particle energies in the system
    float
        Returns the average energy per particle in the system
    '''
    for n, i in enumerate(range(N)):
        ek = 0.5 * mass * (v[i,0] ** 2 + v[i, 1] ** 2)
        energies[i] = ek
    
    return np.sum(energies), np.mean(energies)

# print energy before simulation
print(total_energy(v, mass, N))

# loop to run simulation without visualisation for an amount of timesteps
for i in range(1000):
    resolve_collisions(r, v, radius)
    wall_collisions(r, v, radius, box_size)
    MSDs.append(diffusion(r))
    r[:] += v * dt


# run visualizer
visualizer = GasVisualizer(box_size=box_size, radius=radius)
visualizer.run(r, update_simulation, filled=fill)

# print energy after simulation
print(total_energy(v, mass, N))

# generate time array for plotting diffusion
times = [i * dt for i in range(len(MSDs))]

# create array with the magnitudes of the velocities at the end of the simulation
velocities = np.zeros(len(v))
for i, vel in enumerate(v):
    thing = np.sqrt( (vel[0])**2 + (vel[1])**2 )
    velocities[i] = thing


energy_total, average_energy = total_energy(v, mass, N)

# generate boltzman_distribution for plot
s = np.linspace(0,speeds**2, 100)
boltzman_distribution = mass * s / average_energy * np.exp((-0.5*mass*s**2)/average_energy)

# plot diffusion as function of time and plot histogram of final velocities of particles
fig, ax = plt.subplots(2)
ax[0].plot(times ,MSDs)
ax[0].set(xlabel=r'Time (s)', ylabel='Diffusion')
ax[1].hist(velocities, bins=25, density=True)
ax[1].plot(s, boltzman_distribution)
ax[1].set(xlabel=r'Velocity (m/s)', ylabel=r'Distribution')
plt.show()
