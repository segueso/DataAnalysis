import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import quad, dblquad # for numerical integration
from scipy.special import ellipk 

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
        self.name = kwargs.get('name', 'XXX Magnet')
        self.geometry = kwargs.get('geometry', 'cylinder')
        if self.geometry == 'cylinder': # in meters
            self.radius = kwargs.get('radius', 0.01)
            self.height = kwargs.get('height', 0.02)
            self.object = [[self.radius, 0],
                           [-self.radius, 0],
                           [-self.radius, -self.height],
                           [self.radius, -self.height]]
        elif self.geometry == 'block': # in meters
            self.length = kwargs.get('length', 0.01)
            self.width = kwargs.get('width', 0.01)
            self.height = kwargs.get('height', 0.01)
            self.object = None
        else:
            raise ValueError("Geometry must be 'cylinder' or 'block'.")
        
        self.mu = kwargs.get('relative_permeability', 1.0) * MU0
        self.b_rem = kwargs.get('remanence_field', 1.0)  # in Tesla
        self.surface_magnetization = self.b_rem / self.mu  # in A/m
        # self.M = self.b_rem / MU0  # magnetization (A/m)
        self.magn_axis = kwargs.get('magnetic_axis', [0, 0, 1])

        self.origin = [0, 0, 0] 

    def get_object(self):
        pts = []
        for i in range(len(self.object)):
            coord = [x*1e3 for x in self.object[i]]
            pts.append(coord)

        return pts
        

        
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

        self.B = None  # Will hold the magnetic field components
        self.grid = None  # Will hold the grid coordinates for the field

    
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

            def angular_integral(rho_prime):
                """
                Analytical solution of angular integral
                This is a complete elliptic integral of the first kind and can be expressed analytically.
                """
                a_sq = (rho_field + rho_prime)**2 + (z_field - z_surface)**2
                k_sq = 4 * rho_field * rho_prime / a_sq

                return 4 * ellipk(k_sq) / np.sqrt(a_sq)
            
            # Numerical integration alternative (commented out)
            # def angular_integral_numerical(rho_prime):
            #     def integrand(phi_prime):
            #         return 1 / np.sqrt(rho_field**2 + rho_prime**2 - 
            #                            2*rho_field*rho_prime*np.cos(phi_prime) + 
            #                            (z_field - z_surface)**2)
            #     result, _ = quad(integrand, 0, 2*np.pi)
            #     return result
                
            def radial_integrand(rho_prime):
                return rho_prime * angular_integral(rho_prime)

            integral, _ = quad(radial_integrand, 0.1e-3, self.radius)
            return integral
        
        def bottom_surface(rho_field, z_field):
            """Contribution from bottom surface (z=-height)"""
            z_surface = -self.height
            # The angular integrand is the same as for the top surface, but with z_surface adjusted

            def angular_integrand(rho_prime):
                a_sq = (rho_field + rho_prime)**2 + (z_field - z_surface)**2
                k_sq = 4 * rho_field * rho_prime / a_sq

                return 4 * ellipk(k_sq) / np.sqrt(a_sq)

            def radial_integrand(rho_prime):
                return rho_prime * angular_integrand(rho_prime)
            
            integral, _ = quad(radial_integrand, 0, self.radius)
            return integral
        
        top_contrib = top_surface(rho, z)
        bottom_contrib = bottom_surface(rho, z)

        # Inside magnet -> scalar potential model not valid
        if (rho < self.radius) and (-self.height < z < 0):
            return 0.0

        # Outside magnet -> compute surface potential
        top_contrib = top_surface(rho, z)
        bottom_contrib = bottom_surface(rho, z)

        phi_m = (self.sigma_m / (4 * np.pi)) * (top_contrib - bottom_contrib)
        return phi_m

    def internal_field_cylinder(self):
        """Compute B_z inside a uniformly magnetized cylinder."""

        aspect = 2 * self.radius / self.height
        Nz = 0.5 * (1 - 1 / np.sqrt(1 + aspect**2))
        Bz = self.mu * self.sigma_m * (1 - Nz)
        return Bz
    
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

        B_interal = self.internal_field_cylinder()

        for i, z in enumerate(z_array):
            for j, rho in enumerate(rho_array):
                if (rho < self.radius) and (-self.height < z < 0):
                    B_rho[i, j] = 0
                    B_z[i, j] = B_interal
                else:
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
        drho = rho_max / n_rho / 2  # half step for symmetry
        rho_array = np.linspace(0 + drho, rho_max + drho, n_rho+1)
        z_array = np.linspace(z_range[0], z_range[1], n_z)

        print("Calculating field components in phi=0 plane...")
        print(f"Grid: {n_rho+1} x {n_z} points")
            
        # calculate full field
        B_rho, B_z = self.magn_field_phi0plane(rho_array, z_array)
        # create full field by mirroring and concatenating
        rho_full = np.concatenate((-rho_array[::-1], rho_array))
        B_rho_full = np.hstack((-B_rho[:, ::-1], B_rho))  # flip and sign-invert
        B_z_full   = np.hstack(( B_z[:, ::-1],  B_z))     # flip only

        self.B = [B_rho_full, B_z_full]
        self.grid = [rho_full, z_array]
        return rho_full, z_array, B_rho_full, B_z_full
    
    def rotate_field(self, theta_deg):
        """
        Rotate the magnetic field components by angle phi around the z-axis.
        
        Args:
            phi: rotation angle in degrees
            
        Returns:
            B_rho_rotated, B_z_rotated: rotated magnetic field components
        """
        from scipy.interpolate import griddata
        theta = np.radians(theta_deg)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        rho, z = self.grid
        Brho, Bz = self.B
        X, Z = np.meshgrid(rho, z)  # X = rho

        # Flatten for transformation
        pts = np.vstack([X.ravel(), Z.ravel()]).T
        Bvec = np.vstack([Brho.ravel(), Bz.ravel()])

        # Rotate coordinates
        X_rot = cos_t * X - sin_t * Z
        Z_rot = sin_t * X + cos_t * Z
        Bx_rot = cos_t * Brho - sin_t * Bz
        Bz_rot = sin_t * Brho + cos_t * Bz
        # Define regular grid in rotated space
        xg = np.linspace(np.min(X_rot), np.max(X_rot))
        zg = np.linspace(np.min(Z_rot), np.max(Z_rot))
        Xg, Zg = np.meshgrid(xg, zg)

        # Interpolate fields onto regular grid
        Bxg = griddata((X_rot.ravel(), Z_rot.ravel()), Bx_rot.ravel(), (Xg, Zg), method='linear', fill_value=0)
        Bzg = griddata((X_rot.ravel(), Z_rot.ravel()), Bz_rot.ravel(), (Xg, Zg), method='linear', fill_value=0)

        return Xg, Zg, Bxg, Bzg

    
    def tranlate_field(self, x_dist=0, z_dist=0):
        """
        Translate the magnetic field by given distances in x and z directions.
        
        Args:
            x_dist: x-translation distance in meters (default is 0, no translation)
            z_dist: z-translation distance in meters (default is 0, no translation)
        
        Returns:
            grid_x, grid_z: translated grid coordinates
        """
        rho, z = self.grid
        x_grid, z_grid = np.meshgrid(rho, z)
        
        return x_grid + x_dist, z_grid + z_dist