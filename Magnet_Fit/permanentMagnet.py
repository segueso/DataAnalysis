import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import quad, dblquad # for numerical integration

class PermanentMagnet:
    def __init__(self, **kwargs):
        """
        Initialize the PermanentMagnet object with parameters.

        Assumes the magnet top surface is at z = 0, and the bottom surface is at z = -height.
        Args:
            kwargs: keyword arguments including:
            - geometry: 'cylinder' or 'block' (default is 'cylinder')
            - remanence_field: remanence field strength in Tesla (default is 1.0)
            - relative_permeability: relative permeability of the material (default is 1)
            - magnetic_axis: direction of the magnetization as a list [x, y, z] (default is [0, 0, 1])
        """
        MU0 = 4 * np.pi * 1e-7 # Permeability of free space in T*m/A
        
        self.params = kwargs
        self.geometry = kwargs.get('geometry', 'cylinder')
        if self.geometry == 'cylinder': # in meters
            self.radius = kwargs.get('radius', 0.01)
            self.height = kwargs.get('height', 0.02)
        elif self.geometry == 'block': # in meters
            self.length = kwargs.get('length', 0.01)
            self.width = kwargs.get('width', 0.01)
            self.height = kwargs.get('height', 0.01)
        else:
            raise ValueError("Geometry must be 'cylinder' or 'block'.")
        
        self.mu = kwargs.get('relative_permeability', 1.0) * MU0
        self.b_rem = kwargs.get('remanence_field', 1.0)  # in Tesla
        self.surface_magnetization = self.b_rem  / self.mu
        self.magn_axis = kwargs.get('magnetic_axis', [0, 0, 1])

        self.origin = [0, 0, 0] 
        if self.geometry == 'cylinder':
            self.magnet = [[self.radius, 0],
                           [-self.radius, 0],
                           [-self.radius, -self.height],
                           [self.radius, -self.height]]
        elif self.geometry == 'block':
            self.magnet = None  # Placeholder for block geometry, not implemented yet

class MagneticField:
    """
    Calculate magnetic field of a permanent magnet in cylindrical coordinates.
    Optimized for evaluation in phi = 0, and phi = pi planes.
    """

    def __init__(self, magnet: PermanentMagnet):
        self.radius = magnet.radius
        self.height = magnet.height
        self.mu = magnet.mu
        self.sigma_m = magnet.surface_magnetization
        self.b_rem = magnet.b_rem

    def scalar_potential(self, rho, z):
        """
        Calculate scalar potential at point (rho, phi = 0, z) in cylindrical coordinates.

        Args: 
            rho: radial distance from z-axis
            z: height

        Returns:
            magnetic scalar potential
        """

        def top_surface(rho_field, z_field):
            """Contribution from top surface (z=0)"""
            z_surface = 0

            def angular_integrand(rho_prime):
                """
                Analytical solution of angular integral
                This isa complete elliptic integral of the first kind and can be expressed analytically.
                """
                a_sq = (rho_field + rho_prime)**2 + (z_field - z_surface)**2
                k_sq = 4 * rho_field * rho_prime / a_sq

                if k_sq < 1e-10: #field point on z-axis
                    return 2 * np.pi / np.sqrt(rho_prime**2 + (z_field - z_surface)**2)
                else:
                    # Complete elliptic integral of the first kind
                    from scipy.special import ellipk
                    return 4 *ellipk(k_sq) / np.sqrt(a_sq)
                
            def radial_integrand(rho_prime):
                return rho_prime * angular_integrand(rho_prime)

            integral, _ = quad(radial_integrand, 0, self.radius)
            return integral
        
        def bottom_surface(rho_field, z_field):
            """Contribution from bottom surface (z=-height)"""
            z_surface = -self.height
            # The angular integrand is the same as for the top surface, but with z_surface adjusted

            def angular_integrand(rho_prime):
                a_sq = (rho_field + rho_prime)**2 + (z_field - z_surface)**2
                k_sq = 4 * rho_field * rho_prime / a_sq

                if k_sq < 1e-10: #field point on z-axis
                    return 2 * np.pi / np.sqrt(rho_prime**2 + (z_field - z_surface)**2)
                else:
                    from scipy.special import ellipk
                    return 4 * ellipk(k_sq) / np.sqrt(a_sq)
                
            def radial_integrand(rho_prime):
                return rho_prime * angular_integrand(rho_prime)
            
            integral, _ = quad(radial_integrand, 0, self.radius)
            return integral
        
        top_contrib = top_surface(rho, z)
        bottom_contrib = bottom_surface(rho, z)

        # Calculate the scalar potential
        phi_m = (self.sigma_m / (4 * np.pi)) * (top_contrib - bottom_contrib)
        return phi_m
    
    def scalar_potential_on_axis(self, z):
        """
        Analytical solution for points on the z-axis (rho = 0).
        Much faster than numerical integration.
        """
        term1 = (z) / np.sqrt(self.radius**2 + z**2) # top surface
        term2 = (z + self.height) / np.sqrt(self.radius**2 + (z + self.height)**2) # bottom surface

        phi_m = (self.sigma_m * self.radius**2 / (4 * self.mu)) * (term1 - term2)
        return phi_m
    
    def magn_field_phi0plane(self, rho_array, z_array, delta=1e-6):
        """
        Compute magnetic field components B_rho and B_z in phi=0 plane
        using numerical differentiation of the scalar potential.
        
        Args:
            rho_array: array of radial coordinates
            z_array: array of axial coordinates
            delta: step size for numerical differentiation
            
        Returns:
            B_rho, B_z: magnetic field components
        """
        B_rho = np.zeros((len(z_array), len(rho_array)))
        B_z = np.zeros((len(z_array), len(rho_array)))

        for i, z in enumerate(z_array):
            for j, rho in enumerate(rho_array):
                if rho < delta: # on axis case
                    phi_plus = self.scalar_potential_on_axis(z + delta)
                    phi_minus = self.scalar_potential_on_axis(z - delta)
                    B_z[i, j] = -self.mu * (phi_plus - phi_minus) / (2 * delta)
                    B_rho[i, j] = 0 # symmetry

                else:
                    # numerical gradient
                    phi_plus_rho = self.scalar_potential(rho + delta, z)
                    phi_minus_rho = self.scalar_potential(rho - delta, z)
                    B_rho[i, j] = -self.mu * (phi_plus_rho - phi_minus_rho) / (2 * delta)

                    phi_plus_z = self.scalar_potential(rho, z + delta)
                    phi_minus_z = self.scalar_potential(rho, z - delta)
                    B_z[i, j] = -self.mu * (phi_plus_z - phi_minus_z) / (2 * delta)
                
        return B_rho, B_z

    def optimized_field_calculation(self, rho_max, z_range, n_rho=50, n_z=100):
        """
        Optimized field calculation exploiting analytical solutions on axis and numerical integration elsewhere.
        """

        rho_array = np.linspace(0, rho_max, n_rho)
        z_array = np.linspace(z_range[0], z_range[1], n_z)

        print("Calculating field components in phi=0 plane...")
        print(f"Grid: {n_rho} x {n_z} points")

        # use analyical solution for z-axis
        B_z_axis = np.zeros(n_z)
        for i, z in enumerate(z_array):
            term1 = self.radius**2 / (self.radius**2 + z**2)**(3/2)
            term2 = self.radius**2 / (self.radius**2 + (z + self.height)**2)**(3/2)

            B_z_axis[i] = (self.b_rem  * self.radius**2 / 4) * (term1 - term2)
            
        # calculate full field
        B_rho, B_z = self.magn_field_phi0plane(rho_array, z_array)

        # replace first column with analytical solution on axis
        B_z[:, 0] = B_z_axis
        B_rho[:, 0] = 0  # symmetry

        return rho_array, z_array, B_rho, B_z