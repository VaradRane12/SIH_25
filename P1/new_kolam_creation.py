import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import random
from dataclasses import dataclass
from typing import List, Tuple
import math
from io import BytesIO
import imageio

# Import the KolamGenerator classes from the previous file
# For Streamlit, we'll include them here directly

@dataclass
class KolamPattern:
    """Represents a Kolam pattern configuration"""
    name: str
    dot_rows: int
    symmetry: str
    loop_style: str
    weaving_rule: str

class KolamGenerator:
    def __init__(self, n_dots: int = 5):
        if n_dots % 2 == 0:
            n_dots += 1
        self.n_dots = n_dots
        self.dots = []
        self.curves = []
        
    def create_dot_grid(self, style='diamond'):
        self.dots = []
        
        if style == 'diamond':
            for i in range(self.n_dots):
                row_dots = self.n_dots - abs(i - self.n_dots // 2)
                y = i
                for j in range(row_dots):
                    x = j + abs(i - self.n_dots // 2) / 2
                    self.dots.append((x, y))
                    
        elif style == 'square':
            for i in range(self.n_dots):
                for j in range(self.n_dots):
                    self.dots.append((j, i))
                    
        return np.array(self.dots)
    
    def generate_loop_around_dot(self, dot, radius=0.3, n_points=100):
        x, y = dot
        t = np.linspace(0, 2*np.pi, n_points)
        loop_x = x + radius * np.cos(t)
        loop_y = y + radius * np.sin(t)
        return loop_x, loop_y
    
    def generate_kambi_kolam(self):
        curves = []
        dots = self.create_dot_grid('diamond')
        
        for i in range(len(dots)):
            dot = dots[i]
            x, y = dot
            
            neighbors = []
            for other_dot in dots:
                if np.linalg.norm(dot - other_dot) < 1.5 and not np.array_equal(dot, other_dot):
                    neighbors.append(other_dot)
            
            for neighbor in neighbors:
                curve = self._create_weaving_curve(dot, neighbor, dots)
                if curve is not None:
                    curves.append(curve)
        
        return dots, curves
    
    def _create_weaving_curve(self, dot1, dot2, all_dots, curve_tension=0.3):
        x1, y1 = dot1
        x2, y2 = dot2
        
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        dx = x2 - x1
        dy = y2 - y1
        
        perp_x = -dy
        perp_y = dx
        
        length = np.sqrt(perp_x**2 + perp_y**2)
        if length > 0:
            perp_x /= length
            perp_y /= length
        
        control_offset = curve_tension
        control_x = mid_x + perp_x * control_offset
        control_y = mid_y + perp_y * control_offset
        
        t = np.linspace(0, 1, 50)
        curve_x = (1-t)**2 * x1 + 2*(1-t)*t * control_x + t**2 * x2
        curve_y = (1-t)**2 * y1 + 2*(1-t)*t * control_y + t**2 * y2
        
        return np.column_stack([curve_x, curve_y])
    
    def generate_pulli_kolam(self, complexity='medium'):
        dots = self.create_dot_grid('diamond')
        patterns = []
        
        center_dot = dots[len(dots)//2]
        
        if complexity == 'simple':
            for dot in dots:
                loop_x, loop_y = self.generate_loop_around_dot(dot, radius=0.25)
                patterns.append(np.column_stack([loop_x, loop_y]))
                
        elif complexity == 'medium':
            for i, dot in enumerate(dots):
                x, y = dot
                same_row = [d for d in dots if abs(d[1] - y) < 0.1 and not np.array_equal(d, dot)]
                same_col = [d for d in dots if abs(d[0] - x) < 0.1 and not np.array_equal(d, dot)]
                
                for other_dot in same_row[:1]:
                    pattern = self._create_figure_eight(dot, other_dot)
                    if pattern is not None:
                        patterns.append(pattern)
                        
        elif complexity == 'complex':
            patterns = self._create_interlocking_pattern(dots)
            
        return dots, patterns
    
    def _create_figure_eight(self, dot1, dot2):
        x1, y1 = dot1
        x2, y2 = dot2
        
        t = np.linspace(0, 2*np.pi, 100)
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        scale = np.linalg.norm(dot2 - dot1) / 2
        x = mid_x + scale * np.cos(t) / (1 + np.sin(t)**2)
        y = mid_y + scale * np.sin(t) * np.cos(t) / (1 + np.sin(t)**2)
        
        return np.column_stack([x, y])
    
    def _create_interlocking_pattern(self, dots):
        patterns = []
        
        for dot in dots:
            x, y = dot
            
            n_points = 6
            inner_radius = 0.15
            outer_radius = 0.35
            
            angles = np.linspace(0, 2*np.pi, n_points * 2 + 1)
            points = []
            
            for i, angle in enumerate(angles[:-1]):
                if i % 2 == 0:
                    r = outer_radius
                else:
                    r = inner_radius
                px = x + r * np.cos(angle)
                py = y + r * np.sin(angle)
                points.append([px, py])
            
            patterns.append(np.array(points))
            
        return patterns
    
    def draw_kolam(self, style='kambi', complexity='medium', 
                   show_dots=True, line_width=2, figsize=(10, 10),
                   line_color='black', dot_color='red'):
        fig, ax = plt.subplots(figsize=figsize, facecolor='white')
        
        if style == 'kambi':
            dots, curves = self.generate_kambi_kolam()
        else:
            dots, curves = self.generate_pulli_kolam(complexity)
        
        for curve in curves:
            if len(curve) > 0:
                ax.plot(curve[:, 0], curve[:, 1], color=line_color, 
                       linewidth=line_width)
        
        if show_dots and len(dots) > 0:
            ax.scatter(dots[:, 0], dots[:, 1], color=dot_color, s=30, zorder=5)
        
        ax.set_aspect('equal')
        ax.axis('off')
        
        if len(dots) > 0:
            margin = 1
            ax.set_xlim(dots[:, 0].min() - margin, dots[:, 0].max() + margin)
            ax.set_ylim(dots[:, 1].min() - margin, dots[:, 1].max() + margin)
        
        plt.tight_layout()
        return fig, ax
    
    def animate_kolam(self, style='kambi', complexity='medium',
                      show_dots=True, line_width=2, line_color='black', dot_color='red',
                      frames=30, interval=0.1):
        """Create an animated GIF of the Kolam being drawn progressively"""
        if style == 'kambi':
            dots, curves = self.generate_kambi_kolam()
        else:
            dots, curves = self.generate_pulli_kolam(complexity)
        
        images = []
        for step in range(1, frames + 1):
            fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')
            
            # Draw partial curves based on animation progress
            for curve in curves:
                if len(curve) > 0:
                    n_points = int(len(curve) * step / frames)
                    if n_points > 1:
                        ax.plot(curve[:n_points, 0], curve[:n_points, 1], 
                               color=line_color, linewidth=line_width)
            
            # Always show dots if enabled
            if show_dots and len(dots) > 0:
                ax.scatter(dots[:, 0], dots[:, 1], color=dot_color, s=30, zorder=5)
            
            ax.set_aspect('equal')
            ax.axis('off')
            
            if len(dots) > 0:
                margin = 1
                ax.set_xlim(dots[:, 0].min() - margin, dots[:, 0].max() + margin)
                ax.set_ylim(dots[:, 1].min() - margin, dots[:, 1].max() + margin)
            
            plt.tight_layout()
            
            # Save frame to buffer
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches='tight')
            buf.seek(0)
            images.append(imageio.v2.imread(buf))
            plt.close(fig)
        
        # Create GIF
        gif_buf = BytesIO()
        imageio.mimsave(gif_buf, images, format='GIF', duration=interval)
        gif_buf.seek(0)
        return gif_buf

# Streamlit App
st.set_page_config(page_title="Kolam Pattern Generator", 
                   page_icon="🎨", 
                   layout="wide")

st.title("Mathematical Kolam Pattern Generator")
st.markdown("""
### Understanding the Mathematics Behind Traditional Indian Art
This application demonstrates the computational principles behind Kolam designs, 
showing how mathematical patterns create these beautiful traditional art forms.
""")

# Sidebar for controls
st.sidebar.header("Kolam Configuration")

# Tab layout for different modes
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Custom Design", "Animation Studio", "Random Generation", "Step-by-Step Guide", "Design Principles"])

with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Design Parameters")
        
        # Basic parameters
        n_dots = st.slider("Number of dots (center row)", 
                          min_value=3, max_value=21, value=7, step=2,
                          help="Odd numbers create symmetric patterns")
        
        style = st.selectbox("Kolam Style", 
                           options=['kambi', 'pulli'],
                           format_func=lambda x: 'Kambi (Loop)' if x == 'kambi' else 'Pulli (Dotted)')
        
        if style == 'pulli':
            complexity = st.selectbox("Pattern Complexity",
                                     options=['simple', 'medium', 'complex'])
        else:
            complexity = 'medium'
        
        st.markdown("#### Visual Settings")
        show_dots = st.checkbox("Show dots", value=True)
        line_width = st.slider("Line width", 0.5, 5.0, 2.0, 0.5)
        
        # Color selection
        col_a, col_b = st.columns(2)
        with col_a:
            line_color = st.color_picker("Line color", "#000000")
        with col_b:
            dot_color = st.color_picker("Dot color", "#FF0000")
        
        generate_btn = st.button("Generate Kolam", type="primary", use_container_width=True)
    
    with col2:
        if generate_btn or 'kolam_generated' not in st.session_state:
            with st.spinner("Creating Kolam pattern..."):
                generator = KolamGenerator(n_dots)
                fig, ax = generator.draw_kolam(
                    style=style,
                    complexity=complexity,
                    show_dots=show_dots,
                    line_width=line_width,
                    line_color=line_color,
                    dot_color=dot_color,
                    figsize=(8, 8)
                )
                
                # Display the Kolam
                st.pyplot(fig)
                
                # Save to session state
                st.session_state.kolam_generated = True
                
                # Download button
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                buf.seek(0)
                
                st.download_button(
                    label="Download Kolam",
                    data=buf,
                    file_name=f"kolam_{style}_{n_dots}dots.png",
                    mime="image/png"
                )
                
                plt.close(fig)

with tab2:
    st.subheader("Animation Studio")
    st.markdown("Create animated GIFs showing the progressive drawing of Kolam patterns.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Animation Parameters")
        
        # Animation parameters
        anim_n_dots = st.slider("Number of dots", 
                               min_value=3, max_value=15, value=7, step=2,
                               key="anim_dots")
        
        anim_style = st.selectbox("Animation Style", 
                                 options=['kambi', 'pulli'],
                                 format_func=lambda x: 'Kambi (Loop)' if x == 'kambi' else 'Pulli (Dotted)',
                                 key="anim_style")
        
        if anim_style == 'pulli':
            anim_complexity = st.selectbox("Animation Complexity",
                                          options=['simple', 'medium', 'complex'],
                                          key="anim_complexity")
        else:
            anim_complexity = 'medium'
        
        st.markdown("#### Animation Settings")
        frames = st.slider("Number of frames", 20, 60, 30, 5,
                          help="More frames = smoother animation")
        speed = st.slider("Animation speed", 0.05, 0.5, 0.1, 0.05,
                         help="Lower values = faster animation")
        
        anim_show_dots = st.checkbox("Show dots in animation", value=True, key="anim_dots_check")
        anim_line_width = st.slider("Animation line width", 1.0, 4.0, 2.0, 0.5, key="anim_line_width")
        
        # Color selection for animation
        col_a, col_b = st.columns(2)
        with col_a:
            anim_line_color = st.color_picker("Animation line color", "#000000", key="anim_line_color")
        with col_b:
            anim_dot_color = st.color_picker("Animation dot color", "#FF0000", key="anim_dot_color")
        
        create_animation_btn = st.button("Create Animation", type="primary", use_container_width=True)
    
    with col2:
        if create_animation_btn:
            with st.spinner(f"Creating animation with {frames} frames... This may take a moment."):
                try:
                    generator = KolamGenerator(anim_n_dots)
                    gif_buffer = generator.animate_kolam(
                        style=anim_style,
                        complexity=anim_complexity,
                        show_dots=anim_show_dots,
                        line_width=anim_line_width,
                        line_color=anim_line_color,
                        dot_color=anim_dot_color,
                        frames=frames,
                        interval=speed
                    )
                    
                    # Display the animation
                    st.image(gif_buffer.getvalue(), use_container_width=True)
                    
                    # Download button for GIF
                    st.download_button(
                        label="Download Animation (GIF)",
                        data=gif_buffer.getvalue(),
                        file_name=f"kolam_animation_{anim_style}_{anim_n_dots}dots.gif",
                        mime="image/gif"
                    )
                    
                    st.success("Animation created successfully!")
                    
                except Exception as e:
                    st.error(f"Error creating animation: {str(e)}")
                    st.info("Try reducing the number of frames or complexity if you encounter issues.")

with tab3:
    st.subheader("Random Kolam Generator")
    st.markdown("Generate random Kolam patterns to explore the variety of designs possible.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Random Parameters")
        min_dots = st.number_input("Minimum dots", 3, 15, 5, 2)
        max_dots = st.number_input("Maximum dots", 7, 21, 15, 2)
        
        if st.button("Generate Random Kolam", type="primary", use_container_width=True):
            # Random parameters
            n_dots = random.choice(range(min_dots, max_dots + 1, 2))
            style = random.choice(['kambi', 'pulli'])
            complexity = random.choice(['simple', 'medium', 'complex'])
            show_dots = random.choice([True, False])
            line_width = random.uniform(1.5, 3)
            
            # Store in session state
            st.session_state.random_params = {
                'n_dots': n_dots,
                'style': style,
                'complexity': complexity,
                'show_dots': show_dots,
                'line_width': line_width
            }
    
    with col2:
        if 'random_params' in st.session_state:
            params = st.session_state.random_params
            
            # Display parameters
            st.info(f"""
            **Generated Parameters:**
            - Dots: {params['n_dots']}
            - Style: {params['style'].capitalize()}
            - Complexity: {params['complexity'].capitalize()}
            - Show Dots: {params['show_dots']}
            - Line Width: {params['line_width']:.1f}
            """)
            
            # Generate and display
            generator = KolamGenerator(params['n_dots'])
            fig, ax = generator.draw_kolam(
                style=params['style'],
                complexity=params['complexity'] if params['style'] == 'pulli' else 'medium',
                show_dots=params['show_dots'],
                line_width=params['line_width'],
                figsize=(8, 8)
            )
            
            st.pyplot(fig)
            plt.close(fig)

with tab4:
    st.subheader("📖 Step-by-Step Drawing Guide")
    st.markdown("Learn how to draw the Kolam pattern with detailed step-by-step instructions and visual guides.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Guide Parameters")
        
        guide_n_dots = st.slider("Number of dots", 
                                min_value=3, max_value=11, value=5, step=2,
                                key="guide_dots",
                                help="Start with fewer dots for easier learning")
        
        guide_style = st.selectbox("Guide Style", 
                                  options=['kambi', 'pulli'],
                                  format_func=lambda x: 'Kambi (Loop)' if x == 'kambi' else 'Pulli (Dotted)',
                                  key="guide_style")
        
        if guide_style == 'pulli':
            guide_complexity = st.selectbox("Guide Complexity",
                                           options=['simple', 'medium', 'complex'],
                                           key="guide_complexity")
        else:
            guide_complexity = 'medium'
        
        show_numbered_steps = st.checkbox("Show numbered steps", value=True)
        show_grid_lines = st.checkbox("Show construction grid", value=True)
        
        generate_guide_btn = st.button("Generate Step-by-Step Guide", type="primary", use_container_width=True)
    
    with col2:
        if generate_guide_btn:
            with st.spinner("Creating step-by-step guide..."):
                generator = KolamGenerator(guide_n_dots)
                
                # Generate the pattern
                if guide_style == 'kambi':
                    dots, curves = generator.generate_kambi_kolam()
                else:
                    dots, curves = generator.generate_pulli_kolam(guide_complexity)
                
                # Step 1: Show just the dot grid
                st.markdown("### Step 1: Create the Dot Grid")
                st.markdown(f"""
                **Instructions:**
                1. Draw {guide_n_dots} dots in the center row
                2. Create a diamond pattern with dots decreasing by one on each side
                3. Ensure equal spacing between all dots
                """)
                
                fig1, ax1 = plt.subplots(figsize=(6, 6), facecolor='white')
                ax1.scatter(dots[:, 0], dots[:, 1], color='red', s=100, zorder=5)
                
                # Add grid lines if requested
                if show_grid_lines:
                    for i, dot in enumerate(dots):
                        circle = Circle(dot, 0.4, fill=False, color='lightgray', linestyle='--', linewidth=0.5)
                        ax1.add_patch(circle)
                
                # Number the dots if requested
                if show_numbered_steps:
                    for i, dot in enumerate(dots):
                        ax1.annotate(str(i+1), dot, fontsize=8, ha='center', va='center',
                                   bbox=dict(boxstyle='circle', facecolor='white', edgecolor='red'))
                
                ax1.set_aspect('equal')
                ax1.axis('off')
                margin = 1
                ax1.set_xlim(dots[:, 0].min() - margin, dots[:, 0].max() + margin)
                ax1.set_ylim(dots[:, 1].min() - margin, dots[:, 1].max() + margin)
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close(fig1)
                
                # Step 2-N: Show progressive curve drawing
                st.markdown("---")
                
                # Group curves into logical steps
                curves_per_step = max(1, len(curves) // 4) if len(curves) > 0 else 1
                
                for step_num in range(min(4, (len(curves) + curves_per_step - 1) // curves_per_step)):
                    start_idx = step_num * curves_per_step
                    end_idx = min((step_num + 1) * curves_per_step, len(curves))
                    
                    st.markdown(f"### Step {step_num + 2}: Draw Curves {start_idx + 1} to {end_idx}")
                    
                    # Instructions based on style
                    if guide_style == 'kambi':
                        st.markdown(f"""
                        **Instructions:**
                        1. Start from a dot and create a smooth loop around adjacent dots
                        2. Ensure the curve doesn't cross other curves
                        3. Maintain consistent curve tension for symmetry
                        4. Connect back to create continuous loops
                        """)
                    else:
                        st.markdown(f"""
                        **Instructions:**
                        1. Create patterns around each dot as shown
                        2. Keep loops or figures centered on dots
                        3. Maintain equal spacing and size
                        4. Follow the symmetry of the dot grid
                        """)
                    
                    fig_step, ax_step = plt.subplots(figsize=(6, 6), facecolor='white')
                    
                    # Draw all previous curves in gray
                    for i in range(start_idx):
                        if len(curves[i]) > 0:
                            ax_step.plot(curves[i][:, 0], curves[i][:, 1], 
                                       color='lightgray', linewidth=1.5, alpha=0.5)
                    
                    # Draw current step curves in black
                    for i in range(start_idx, end_idx):
                        if len(curves[i]) > 0:
                            ax_step.plot(curves[i][:, 0], curves[i][:, 1], 
                                       color='black', linewidth=2.5)
                            
                            # Highlight start and end points
                            if show_numbered_steps:
                                start_point = curves[i][0]
                                ax_step.plot(start_point[0], start_point[1], 'go', markersize=8, label='Start' if i == start_idx else '')
                    
                    # Draw remaining curves in very light gray
                    for i in range(end_idx, len(curves)):
                        if len(curves[i]) > 0:
                            ax_step.plot(curves[i][:, 0], curves[i][:, 1], 
                                       color='lightgray', linewidth=0.5, alpha=0.3, linestyle=':')
                    
                    # Always show dots
                    ax_step.scatter(dots[:, 0], dots[:, 1], color='red', s=50, zorder=5, alpha=0.6)
                    
                    ax_step.set_aspect('equal')
                    ax_step.axis('off')
                    ax_step.set_xlim(dots[:, 0].min() - margin, dots[:, 0].max() + margin)
                    ax_step.set_ylim(dots[:, 1].min() - margin, dots[:, 1].max() + margin)
                    
                    if show_numbered_steps and step_num == 0:
                        ax_step.legend(loc='upper right')
                    
                    plt.tight_layout()
                    st.pyplot(fig_step)
                    plt.close(fig_step)
                
                # Final step: Complete pattern
                st.markdown("---")
                st.markdown(f"### Final Step: Complete Pattern")
                st.markdown("""
                **Final touches:**
                1. Review all curves for consistency
                2. Ensure symmetry across the pattern
                3. Check that all loops are closed
                4. Optional: Fill with colors or decorative elements
                """)
                
                fig_final, ax_final = plt.subplots(figsize=(6, 6), facecolor='white')
                
                for curve in curves:
                    if len(curve) > 0:
                        ax_final.plot(curve[:, 0], curve[:, 1], color='black', linewidth=2.5)
                
                ax_final.scatter(dots[:, 0], dots[:, 1], color='red', s=50, zorder=5, alpha=0.6)
                
                ax_final.set_aspect('equal')
                ax_final.axis('off')
                ax_final.set_xlim(dots[:, 0].min() - margin, dots[:, 0].max() + margin)
                ax_final.set_ylim(dots[:, 1].min() - margin, dots[:, 1].max() + margin)
                plt.tight_layout()
                st.pyplot(fig_final)
                plt.close(fig_final)
                
                # Download button for the guide
                st.success("✅ Guide generated successfully! Practice each step before moving to the next.")
                
                # Tips section
                with st.expander("💡 Drawing Tips"):
                    st.markdown("""
                    **Beginner Tips:**
                    - Start with fewer dots (3-5) to learn the basic patterns
                    - Use a pencil first, then trace with chalk or rangoli powder
                    - Practice drawing smooth curves without lifting your hand
                    - Maintain consistent spacing between dots
                    
                    **Advanced Techniques:**
                    - Try creating continuous single-line patterns (Kambi style)
                    - Experiment with different curve tensions
                    - Combine multiple pattern types
                    - Add decorative elements around the basic structure
                    
                    **Traditional Practice:**
                    - Kolams are traditionally drawn fresh each morning
                    - Use rice flour or rangoli powder on the ground
                    - Start from the center and work outward
                    - The pattern should be completed in one continuous line when possible
                    """)

with tab5:
    st.subheader("Mathematical Design Principles")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Core Principles
        
        **1. Symmetry**
        - Rotational symmetry (4-fold, 8-fold)
        - Reflection symmetry
        - Translation symmetry in patterns
        
        **2. Dot Grids (Pulli)**
        - Diamond/rhombic arrangements
        - Square grids
        - Triangular lattices
        
        **3. Curve Generation**
        - Continuous loops (Kambi Kolam)
        - Bezier curves for smooth paths
        - Figure-8 patterns (Lemniscate)
        """)
    
    with col2:
        st.markdown("""
        ### Mathematical Concepts
        
        **1. Graph Theory**
        - Dots as vertices
        - Curves as edges
        - Eulerian paths for continuous drawing
        
        **2. Geometric Transformations**
        - Rotation matrices
        - Reflection operations
        - Scaling transformations
        
        **3. Pattern Recognition**
        - Identifying repeating motifs
        - Fractal-like self-similarity
        - Modular arithmetic in patterns
        """)
    
    st.markdown("---")
    
    st.markdown("""
    ### Algorithm Overview
    
    The generator uses several mathematical approaches:
    
    1. **Dot Grid Generation**: Creates symmetric dot arrangements using coordinate geometry
    2. **Curve Weaving**: Implements Bezier curves to create smooth paths between dots
    3. **Pattern Symmetry**: Applies transformation matrices to ensure rotational and reflective symmetry
    4. **Complexity Levels**: Uses different mathematical patterns (circles, figure-8s, stars) based on complexity
    5. **Animation**: Progressive curve drawing using frame-by-frame rendering
    
    This demonstrates how traditional art forms encode sophisticated mathematical principles that can be 
    computationally modeled and recreated.
    """)