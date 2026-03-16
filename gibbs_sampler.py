#!/usr/bin/env python3
"""Gibbs sampler — sample from multivariate distributions."""
import random, math

def gibbs_bivariate_normal(mu1, mu2, s1, s2, rho, n_samples, burn_in=500):
    """Sample from bivariate normal via Gibbs."""
    x, y = mu1, mu2; samples = []
    for i in range(n_samples + burn_in):
        # Sample x | y
        cond_mu_x = mu1 + rho * s1/s2 * (y - mu2)
        cond_s_x = s1 * math.sqrt(1 - rho**2)
        x = random.gauss(cond_mu_x, cond_s_x)
        # Sample y | x
        cond_mu_y = mu2 + rho * s2/s1 * (x - mu1)
        cond_s_y = s2 * math.sqrt(1 - rho**2)
        y = random.gauss(cond_mu_y, cond_s_y)
        if i >= burn_in: samples.append((x, y))
    return samples

def main():
    random.seed(42)
    samples = gibbs_bivariate_normal(0, 0, 1, 1, 0.8, 5000)
    mx = sum(x for x,y in samples)/len(samples)
    my = sum(y for x,y in samples)/len(samples)
    print(f"Mean: ({mx:.4f}, {my:.4f})")

if __name__ == "__main__": main()
