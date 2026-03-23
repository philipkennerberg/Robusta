#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robusta: a functional regression app
by Philip Kennerberg

License: Non-commercial use only.

This software may not be used for commercial purposes, including
integration into proprietary systems, internal tools, or financial
models, without explicit prior written permission from the author.

Copyright (c) 2026 Philip Kennerberg
"""

"""
GUI for the functional regression app.

This file contains:
- Tkinter GUI
- File loading dialogs
- Parameter selection (basis, K, gamma, etc.)
- Plotting via matplotlib
- Calls to logic.py (NO logic inside GUI)

All heavy logic is delegated to logic.py.
"""

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import pyplot as plt
from matplotlib.widgets import CheckButtons
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, simpledialog
import numpy as np
import os
print("RUNNING gui.py:", __file__)
print("CWD:", os.getcwd())
# matplotlib (optional but expected)
try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False

# import all logic (incl. ScrollableFrame, load_array_from_csv etc.)
from logic import *

# Import all logic from logic.py
from logic import (
    load_array_from_csv,
    BASIS_CHOICES,
    classical_scalar_regression,
    classical_functional_regression,
    robust_scalar_worstrisk,
    robust_functional_worstrisk,
    build_synthetic_eigendirection_shift,
    plot_fpca_basis,
    plot_fpca_scree
)

import logic
print("USING logic.py:", logic.__file__)
# ============================================================
#  GUI Application
# ============================================================


class FunctionalRegressionApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Robusta (Non-commercial license)")
        # Important: initialize last_info storage for diagnostics
        self.last_info = None
        self.last_plot_data = None
        self.last_beta_scalar = None
        self.last_B = None
        self.last_beta_kernels = None
        self.last_grid_X_list = None
        self.last_grid_Y = None
        self.last_K_list = None
        self.last_beta_O = None
        self.last_beta_A = None
        self.last_beta_WR = None
        self.target_type = tk.StringVar(value="scalar")
        self.k_y_var = tk.StringVar(value="10")
        self.y_basis_var = tk.StringVar(value="Cosine")
        self.y_basis_mode = tk.StringVar(value="custom")
        self.y_bs_degree_var = tk.StringVar(value="3")
        self.p_var = tk.StringVar(value="1")
        #self.target_score_cutoff_var = tk.StringVar(value="1e-10")
        self.cov_score_cutoff_vars = []  # will be resized in _rebuild_covariate_rows
        self.mode_var = tk.StringVar(value="classical")
        self.gamma_var = tk.StringVar(value="1.0")
        self.gamma_plot_max_var = tk.StringVar(value="10")
        self.lambda_var = tk.StringVar(value="1.0")

        self.y_O_file_var = tk.StringVar()
        self.grid_y_O_file_var = tk.StringVar()
        self.y_A_file_var = tk.StringVar()
        self.grid_y_A_file_var = tk.StringVar()
        self.y_O_test_file_var = tk.StringVar()
        self.grid_y_O_test_file_var = tk.StringVar()
        self.y_A_test_file_var = tk.StringVar()
        self.grid_y_A_test_file_var = tk.StringVar()

        self.cov_rows = []
        self._yA_widgets = []
        # --- CV vars (manual vs CV + folds/shuffle/seed/stratify) ---
        self._init_cv_vars()

        self._build_gui()
        self._show_license_popup()
        self._rebuild_covariate_rows()
        self._update_mode_widgets()
        
        # --- prediction / residuals state (added) ---
        self.last_pred_O = None
        self.last_resid_O = None
        self.last_metrics_O = None

        self.last_pred_A = None
        self.last_resid_A = None
        self.last_metrics_A = None

        # mean curve for functional target (needed for predict_functional center=True)
        self.last_muY = None

        # optional: store phi_Y if you ever use basis_y=="FPCA" for prediction
        self.last_phi_Y = None

    def _show_license_popup(self):
        popup = tk.Toplevel(self.master)
        popup.title("Robusta – License")
        popup.geometry("600x400")
        popup.transient(self.master)
        popup.grab_set()  # modal

        text = (
            "Robusta: A functional regression tool\n"
            "by Philip Kennerberg.\n\n"
            "License and Usage Restrictions:\n\n"
            "This software is provided for academic and non-commercial use only.\n\n"
            "Commercial use is strictly prohibited without explicit prior written permission "
            "from the author.\n"
            "This includes, but is not limited to, use in proprietary systems, financial or "
            "trading models,\ninternal tools within commercial organizations, or paid services.\n\n"
            "The purpose of this restriction is to allow open academic use while preventing "
            "unauthorized commercial exploitation of the methodology and implementation.\n\n"
            "For commercial licensing inquiries, contact the author."
        )

        frame = tk.Frame(popup)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        txt = tk.Text(frame, wrap="word", height=15)
        txt.insert("1.0", text)
        txt.config(state="disabled")
        txt.pack(fill="both", expand=True)

        btn = tk.Button(popup, text="OK", command=popup.destroy)
        btn.pack(pady=10)

        # Center window
        popup.update_idletasks()
        w = popup.winfo_width()
        h = popup.winfo_height()
        x = (popup.winfo_screenwidth() // 2) - (w // 2)
        y = (popup.winfo_screenheight() // 2) - (h // 2)
        popup.geometry(f"+{x}+{y}")

        self.master.wait_window(popup)

    def _build_gui(self):
        pad = 4

        f_type = tk.LabelFrame(self.master, text="Target type")
        f_type.grid(row=0, column=0, sticky="ew", padx=pad, pady=pad)
        tk.Radiobutton(f_type, text="Scalar Y",
                       variable=self.target_type, value="scalar")\
            .grid(row=0, column=0, padx=4, pady=2, sticky="w")
        tk.Radiobutton(f_type, text="Functional Y",
                       variable=self.target_type, value="functional")\
            .grid(row=0, column=1, padx=4, pady=2, sticky="w")

        f_mode = tk.LabelFrame(self.master, text="Regression mode")
        f_mode.grid(row=1, column=0, sticky="ew", padx=pad, pady=pad)
        tk.Radiobutton(f_mode, text="Classical (single environment)",
                       variable=self.mode_var, value="classical",
                       command=self._update_mode_widgets)\
            .grid(row=0, column=0, padx=4, pady=2, sticky="w")
        tk.Radiobutton(f_mode, text="Robust (worst-risk, two environments)",
                       variable=self.mode_var, value="robust",
                       command=self._update_mode_widgets)\
            .grid(row=0, column=1, padx=4, pady=2, sticky="w")
        tk.Radiobutton(f_mode, text="Synthetic robust (eigen-direction, single env)",
                       variable=self.mode_var, value="synthetic",
                       command=self._update_mode_widgets)\
            .grid(row=0, column=2, padx=4, pady=2, sticky="w")

        self.gamma_label = tk.Label(
            f_mode,
            text="Gamma γ:"
        )
        self.gamma_entry = tk.Entry(f_mode, textvariable=self.gamma_var, width=8)
        self.gamma_label.grid(row=1, column=0, padx=4, pady=2, sticky="e")
        self.gamma_entry.grid(row=1, column=1, padx=4, pady=2, sticky="w")
        # --- NEW: gamma max for risk-vs-gamma plot ---
        self.gamma_plot_max_label = tk.Label(f_mode, text="γ-max:")
        self.gamma_plot_max_entry = tk.Entry(
            f_mode, textvariable=self.gamma_plot_max_var, width=8
        )
        self.gamma_plot_max_label.grid(row=1, column=4, padx=4, pady=2, sticky="e")
        self.gamma_plot_max_entry.grid(row=1, column=5, padx=4, pady=2, sticky="w")
        self.lambda_label = tk.Label(f_mode, text="Lambda λ (synthetic shift):")
        self.lambda_entry = tk.Entry(f_mode, textvariable=self.lambda_var, width=8)
        self.lambda_label.grid(row=1, column=2, padx=4, pady=2, sticky="e")
        self.lambda_entry.grid(row=1, column=3, padx=4, pady=2, sticky="w")
        # ============================================================
        # CV settings (manual vs CV)
        # ============================================================
        ttk.Separator(f_mode, orient="horizontal").grid(
            row=2, column=0, columnspan=6, sticky="ew", padx=6, pady=(6, 4)
        )

        tk.Label(f_mode, text="Basis selection:").grid(
            row=3, column=0, padx=4, pady=2, sticky="e"
        )
        tk.Radiobutton(
            f_mode, text="Manual (use entered K)", variable=self.use_cv_var, value=0
        ).grid(row=3, column=1, padx=4, pady=2, sticky="w")
        tk.Radiobutton(
            f_mode, text="Selected through CV", variable=self.use_cv_var, value=1
        ).grid(row=3, column=2, padx=4, pady=2, sticky="w")

        tk.Label(f_mode, text="#folds (F):").grid(
            row=4, column=0, padx=4, pady=2, sticky="e"
        )
        tk.Entry(f_mode, textvariable=self.cv_folds_var, width=6).grid(
            row=4, column=1, padx=4, pady=2, sticky="w"
        )

        tk.Checkbutton(f_mode, text="shuffle", variable=self.cv_shuffle_var).grid(
            row=4, column=2, padx=4, pady=2, sticky="w"
        )

        tk.Label(f_mode, text="seed:").grid(
            row=4, column=3, padx=4, pady=2, sticky="e"
        )
        tk.Entry(f_mode, textvariable=self.cv_seed_var, width=8).grid(
            row=4, column=3, padx=48, pady=2, sticky="w"
        )

        tk.Checkbutton(
            f_mode, text="(robust) stratify by environment", variable=self.cv_stratify_var
        ).grid(row=5, column=1, columnspan=3, padx=4, pady=2, sticky="w")

        f_basis = tk.LabelFrame(self.master, text="Basis settings for Y")
        f_basis.grid(row=2, column=0, sticky="ew", padx=pad, pady=pad)

        tk.Label(f_basis, text="K_Y (only for functional Y):")\
            .grid(row=0, column=0, padx=4, pady=2, sticky="w")
        tk.Entry(f_basis, textvariable=self.k_y_var, width=6)\
            .grid(row=0, column=1, padx=4, pady=2, sticky="w")

        # Y basis mode (Custom / FPCA) ---
        tk.Label(f_basis, text="Y basis mode:")\
            .grid(row=0, column=2, padx=4, pady=2, sticky="e")
        tk.Radiobutton(
            f_basis,
            text="Custom",
            variable=self.y_basis_mode,
            value="custom",
            command=self._update_y_basis_mode
        ).grid(row=0, column=3, padx=4, pady=2, sticky="w")
        tk.Radiobutton(
            f_basis,
            text="FPCA",
            variable=self.y_basis_mode,
            value="fpca",
            command=self._update_y_basis_mode
        ).grid(row=0, column=4, padx=4, pady=2, sticky="w")

        # Custom basis + B-splinegrad
        tk.Label(f_basis, text="Custom basis Y:")\
            .grid(row=1, column=0, padx=4, pady=2, sticky="w")
        self.y_basis_menu = ttk.OptionMenu(
            f_basis,
            self.y_basis_var,
            self.y_basis_var.get(),
            "Cosine", "Sine", "Fourier", "Polynomial", "B-spline", "Morlet"
        )
        self.y_basis_menu.grid(row=1, column=1, padx=4, pady=2, sticky="w")

        tk.Label(f_basis, text="Y B-spline degree:")\
            .grid(row=1, column=2, padx=4, pady=2, sticky="e")
        self.y_bs_entry = tk.Entry(f_basis, textvariable=self.y_bs_degree_var, width=6)
        self.y_bs_entry.grid(row=1, column=3, padx=4, pady=2, sticky="w")

        f_Y = tk.LabelFrame(self.master, text="Target files (Y)")
        f_Y.grid(row=3, column=0, sticky="ew", padx=pad, pady=pad)

        self._add_file_row(f_Y, "Y_O file (observational):",
                           self.y_O_file_var, row=0)
        ent_yO_test = tk.Entry(f_Y, textvariable=self.y_O_test_file_var, width=60)
        btn_yO_test = tk.Button(
            f_Y, text="Browse (test)",
            command=lambda: self.y_O_test_file_var.set(filedialog.askopenfilename())
        )
        ent_yO_test.grid(row=0, column=3, sticky="ew", padx=4, pady=2)
        btn_yO_test.grid(row=0, column=4, padx=4, pady=2)
        f_Y.grid_columnconfigure(3, weight=1)
        lbl_yA = tk.Label(f_Y, text="Y_A file (shifted, robust):")
        ent_yA = tk.Entry(f_Y, textvariable=self.y_A_file_var, width=60)
        btn_yA = tk.Button(f_Y, text="Browse",
                           command=lambda: self.y_A_file_var.set(filedialog.askopenfilename()))
        lbl_yA.grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ent_yA.grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        btn_yA.grid(row=1, column=2, padx=4, pady=2)
        ent_yA_test = tk.Entry(f_Y, textvariable=self.y_A_test_file_var, width=60)
        btn_yA_test = tk.Button(
            f_Y, text="Browse (test)",
            command=lambda: self.y_A_test_file_var.set(filedialog.askopenfilename())
        )
        ent_yA_test.grid(row=1, column=3, sticky="ew", padx=4, pady=2)
        btn_yA_test.grid(row=1, column=4, padx=4, pady=2)


        self._add_file_row(f_Y, "grid_Y_O (functional Y only):",
                           self.grid_y_O_file_var, row=2)
        ent_gYO_test = tk.Entry(f_Y, textvariable=self.grid_y_O_test_file_var, width=60)
        btn_gYO_test = tk.Button(
            f_Y, text="Browse (test)",
            command=lambda: self.grid_y_O_test_file_var.set(filedialog.askopenfilename())
        )
        ent_gYO_test.grid(row=2, column=3, sticky="ew", padx=4, pady=2)
        btn_gYO_test.grid(row=2, column=4, padx=4, pady=2)
        f_Y.grid_columnconfigure(3, weight=1)

        lbl_gA = tk.Label(f_Y, text="grid_Y_A (functional/robust):")
        ent_gA = tk.Entry(f_Y, textvariable=self.grid_y_A_file_var, width=60)
        btn_gA = tk.Button(f_Y, text="Browse",
                           command=lambda: self.grid_y_A_file_var.set(filedialog.askopenfilename()))
        lbl_gA.grid(row=3, column=0, sticky="w", padx=4, pady=2)
        ent_gA.grid(row=3, column=1, sticky="ew", padx=4, pady=2)
        btn_gA.grid(row=3, column=2, padx=4, pady=2)
        ent_gYA_test = tk.Entry(f_Y, textvariable=self.grid_y_A_test_file_var, width=60)
        btn_gYA_test = tk.Button(
            f_Y, text="Browse (test)",
            command=lambda: self.grid_y_A_test_file_var.set(filedialog.askopenfilename())
        )
        ent_gYA_test.grid(row=3, column=3, sticky="ew", padx=4, pady=2)
        btn_gYA_test.grid(row=3, column=4, padx=4, pady=2)
        self._yA_widgets = [
            lbl_yA, ent_yA, btn_yA,
            ent_yA_test, btn_yA_test,
            lbl_gA, ent_gA, btn_gA,
            ent_gYA_test, btn_gYA_test
        ]
        # FPCA-plot button for Y (when Y is functional)
        tk.Button(
            f_Y,
            text="Plot FPCA basis (Y)",
            command=self._plot_fpca_Y
        ).grid(row=4, column=0, sticky="w", padx=4, pady=2)

        # FPCA score plot for Y
        btn_scores_Y = tk.Button(
            f_Y,
            text="Plot FPCA scores (Y)",
            command=self._fpca_scores_Y
        )
        btn_scores_Y.grid(row=5, column=0, sticky="w", padx=4, pady=2)

        tk.Button(
            f_Y,
            text="Show scree plot (Y)",
            command=self._plot_fpca_scree_Y
        ).grid(row=6, column=0, sticky="w", padx=4, pady=2)
        tk.Button(
            f_Y,
            text="Reconstruct curve (FPCA, Y)",
            command=self._fpca_reconstruct_Y
        ).grid(row=7, column=0, sticky="w", padx=4, pady=2)
        tk.Button(
            f_Y,
            text="Plot custom basis (Y)",
            command=self._plot_custom_basis_Y
        ).grid(row=8, column=0, sticky="w", padx=4, pady=2)
        tk.Button(f_Y, text="Score diagnostics (Y)",
                  command=self._score_diag_y)\
            .grid(row=13, column=0, sticky="w", pady=(4, 0))
        f_cov = tk.LabelFrame(self.master, text="Covariates")
        f_cov.grid(row=4, column=0, sticky="nsew", padx=pad, pady=pad)
        # Let the covariates frame expand horizontally.
        # Column 1 is the "elastic" column (it contains the p-entry and dominates width).
        f_cov.grid_columnconfigure(0, weight=0)
        f_cov.grid_columnconfigure(1, weight=1)
        f_cov.grid_columnconfigure(2, weight=0)
        f_cov.grid_rowconfigure(1, weight=1)
        tk.Label(f_cov, text="Number of covariates p:")\
            .grid(row=0, column=0, sticky="w", padx=4, pady=2)
        tk.Entry(f_cov, textvariable=self.p_var, width=6)\
            .grid(row=0, column=1, sticky="w", padx=4, pady=2)
        tk.Button(f_cov, text="Update covariates",
                  command=self._rebuild_covariate_rows)\
            .grid(row=0, column=2, sticky="w", padx=4, pady=2)

        self.cov_scroll = ScrollableFrame(f_cov, width=860, height=260)
        self.cov_scroll.grid(row=1, column=0, columnspan=3,
                             sticky="nsew", padx=2, pady=4)
        # Horizontal scrollbar spanning entire X-box
        hscroll_cov = ttk.Scrollbar(
            f_cov,
            orient="horizontal",
            command=self.cov_scroll.canvas.xview
        )
        hscroll_cov.grid(row=2, column=0, columnspan=3, sticky="ew")

        self.cov_scroll.canvas.configure(
            xscrollcommand=hscroll_cov.set
        )
        self.cov_rows_frame = self.cov_scroll.inner

        # --- Row for Run regression + beta diagnostics ---
        btn_frame = tk.Frame(self.master)
        btn_frame.grid(row=5, column=0, pady=6, sticky="w")

        tk.Button(btn_frame, text="Run regression",
                  command=self.run_regression)\
            .pack(side="left", padx=(0, 10))
        tk.Button(
            btn_frame,
            text="Plot risks vs γ (IMSE)",
            command=self._plot_gamma_risks_functional_robust_fixedKx
        ).pack(side="left", padx=(0, 10))
        tk.Button(btn_frame, text="β heatmap",
                  command=self._beta_heatmap_functional)\
            .pack(side="left")
        tk.Button(btn_frame, text="β diagnostics",
                   command=self._beta_diagnostics)\
            .pack(side="left")
        tk.Button(btn_frame, text="Save β",
                  command=self._save_beta_npz)\
            .pack(side="left", padx=(10, 0))
        tk.Button(btn_frame, text="Predict (train)",
                  command=self._predict_train)\
            .pack(side="left", padx=(10, 0))
        tk.Button(btn_frame, text="Predict (test)",
                  command=self._predict_test)\
            .pack(side="left", padx=(10, 0))

        tk.Button(btn_frame, text="Residuals",
                  command=self._plot_residuals)\
            .pack(side="left", padx=(10, 0))
        f_res = tk.LabelFrame(self.master, text="Results")
        f_res.grid(row=6, column=0, sticky="nsew", padx=pad, pady=pad)
        self.results_box = tk.Text(f_res, height=18, width=100)
        self.results_box.pack(fill="both", expand=True)

        self.master.grid_rowconfigure(6, weight=1)
        self.master.grid_columnconfigure(0, weight=1)

    def _add_file_row(self, parent, label, var, row):
        tk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                          padx=4, pady=2)
        tk.Entry(parent, textvariable=var, width=60)\
            .grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        tk.Button(parent, text="Browse",
                  command=lambda: var.set(filedialog.askopenfilename()))\
            .grid(row=row, column=2, padx=4, pady=2)
        parent.grid_columnconfigure(1, weight=1)

    def _rebuild_covariate_rows(self):
        for child in self.cov_rows_frame.winfo_children():
            child.destroy()
        self.cov_rows = []
        try:
            p = max(1, int(self.p_var.get()))
        except Exception:
            p = 1
            self.p_var.set("1")
        # Ensure we have one cutoff var per covariate; preserve existing values when possible
        prev = self.cov_score_cutoff_vars
        prev_vals = [v.get() for v in prev] if isinstance(prev, list) else []
        self.cov_score_cutoff_vars = []
        for i in range(p):
            default_val = prev_vals[i] if i < len(prev_vals) and prev_vals[i] else "1e-10"
            self.cov_score_cutoff_vars.append(tk.StringVar(value=default_val))
        for i in range(p):
            row_info = {}
            block = tk.LabelFrame(self.cov_rows_frame,
                                  text=f"Covariate {i+1}")
            block.grid(row=i, column=0, sticky="ew",
                       padx=6, pady=4, ipadx=2, ipady=2)

            xv_O = tk.StringVar()
            gv_O = tk.StringVar()
            xv_O_test = tk.StringVar()
            gv_O_test = tk.StringVar()
            self._add_file_row(block, "X_O file:", xv_O, row=0)
            tk.Label(block, text="SVD Cutoff").grid(row=0, column=3, sticky="e", padx=4, pady=2)
            tk.Entry(block, textvariable=self.cov_score_cutoff_vars[i], width=12)\
                .grid(row=0, column=4, sticky="w", padx=4, pady=2)
            ent_xO_test = tk.Entry(block, textvariable=xv_O_test, width=45)
            btn_xO_test = tk.Button(
                block, text="Browse (test)",
                command=lambda v=xv_O_test: v.set(filedialog.askopenfilename())
            )
            ent_xO_test.grid(row=0, column=5, sticky="ew", padx=4, pady=2)
            btn_xO_test.grid(row=0, column=6, padx=4, pady=2)
            block.grid_columnconfigure(5, weight=1)
            self._add_file_row(block, "grid_X_O:", gv_O, row=1)
            ent_gO_test = tk.Entry(block, textvariable=gv_O_test, width=45)
            btn_gO_test = tk.Button(
                block, text="Browse (test)",
                command=lambda v=gv_O_test: v.set(filedialog.askopenfilename())
            )
            ent_gO_test.grid(row=1, column=5, sticky="ew", padx=4, pady=2)
            btn_gO_test.grid(row=1, column=6, padx=4, pady=2)
            xv_A = tk.StringVar()
            gv_A = tk.StringVar()
            xv_A_test = tk.StringVar()
            gv_A_test = tk.StringVar()

            lblA1 = tk.Label(block, text="X_A file (robust):")
            entA1 = tk.Entry(block, textvariable=xv_A, width=60)
            btnA1 = tk.Button(block, text="Browse",
                              command=lambda v=xv_A: v.set(filedialog.askopenfilename()))
            lblA1.grid(row=2, column=0, sticky="w", padx=4, pady=2)
            entA1.grid(row=2, column=1, sticky="ew", padx=4, pady=2)
            btnA1.grid(row=2, column=2, padx=4, pady=2)
            ent_xA_test = tk.Entry(block, textvariable=xv_A_test, width=45)
            btn_xA_test = tk.Button(
                block, text="Browse (test)",
                command=lambda v=xv_A_test: v.set(filedialog.askopenfilename())
            )
            ent_xA_test.grid(row=2, column=5, sticky="ew", padx=4, pady=2)
            btn_xA_test.grid(row=2, column=6, padx=4, pady=2)

            lblA2 = tk.Label(block, text="grid_X_A:")
            entA2 = tk.Entry(block, textvariable=gv_A, width=60)
            btnA2 = tk.Button(block, text="Browse",
                              command=lambda v=gv_A: v.set(filedialog.askopenfilename()))
            lblA2.grid(row=3, column=0, sticky="w", padx=4, pady=2)
            entA2.grid(row=3, column=1, sticky="ew", padx=4, pady=2)
            btnA2.grid(row=3, column=2, padx=4, pady=2)
            ent_gA_test = tk.Entry(block, textvariable=gv_A_test, width=45)
            btn_gA_test = tk.Button(
                block, text="Browse (test)",
                command=lambda v=gv_A_test: v.set(filedialog.askopenfilename())
            )
            ent_gA_test.grid(row=3, column=5, sticky="ew", padx=4, pady=2)
            btn_gA_test.grid(row=3, column=6, padx=4, pady=2)
            Ki_var = tk.StringVar(value=self.k_y_var.get())
            basis_var = tk.StringVar(value="Cosine")
            deg_var = tk.StringVar(value="3")

            tk.Label(block, text="K_i (basis functions):")\
                .grid(row=4, column=0, sticky="w", padx=4, pady=2)
            tk.Entry(block, textvariable=Ki_var, width=6)\
                .grid(row=4, column=1, sticky="w", padx=4, pady=2)

            tk.Label(block, text="Basis:")\
                .grid(row=4, column=2, sticky="e", padx=4, pady=2)
            ttk.OptionMenu(block, basis_var, basis_var.get(), *BASIS_CHOICES)\
                .grid(row=4, column=3, sticky="w", padx=4, pady=2)

            tk.Label(block, text="B-spline degree (if B-spline):")\
                .grid(row=5, column=0, sticky="w", padx=4, pady=2)
            tk.Entry(block, textvariable=deg_var, width=6)\
                .grid(row=5, column=1, sticky="w", padx=4, pady=2)
# FPCA-plot button for this covariate (X_O + grid_X_O)
            tk.Button(
                block,
                text="Plot FPCA basis",
                command=lambda xv=xv_O, gv=gv_O: self._plot_fpca_X(xv, gv)
            ).grid(row=6, column=0, columnspan=3,
                   sticky="w", padx=4, pady=2)

            # -----------------------------
            #   Scree-plot button (X)
            # -----------------------------
            tk.Button(
                block,
                text="Show scree plot",
                command=lambda xv=xv_O, gv=gv_O: self._plot_fpca_scree_X(xv, gv)
            ).grid(row=7, column=0, columnspan=3,
                   sticky="w", padx=4, pady=2)

            # -----------------------------
            #   FPCA-score-plot button (X) 
            # -----------------------------
            btn_scores_X = tk.Button(
                block,
                text="Plot FPCA scores (X)",
                command=lambda xv=xv_O, gv=gv_O, xvA=xv_A, gvA=gv_A:
                    self._fpca_scores_X(xv, gv, xvA, gvA)
            )
            btn_scores_X.grid(row=8, column=0, columnspan=3, padx=4, pady=2, sticky="w") 
            
            # -----------------------------
            #   FPCA-rekonstruktion (X)
            # -----------------------------
            tk.Button(
                block,
                text="Reconstruct curve (FPCA, X)",
                command=lambda xv=xv_O, gv=gv_O, xvA=xv_A, gvA=gv_A:
                    self._fpca_reconstruct_X(xv, gv, xvA, gvA)
            ).grid(row=9, column=0,
                   columnspan=3, sticky="w", padx=4, pady=2)
            # -----------------------------
            #   Custom-basis-plot (X)
            # -----------------------------
            tk.Button(
                block,
                text="Plot custom basis (X)",
                command=lambda gv=gv_O, b=basis_var, Ki=Ki_var, deg=deg_var,
                               name=f"X^{i+1}":
                    self._plot_custom_basis_X(gv, b, Ki, deg, name)
            ).grid(row=10, column=0,
                   columnspan=3, sticky="w", padx=4, pady=2)
            tk.Button(block,
              text="Score diagnostics (X^%d)" % (i+1),
              command=lambda j=i: self._score_diag_x(j)
             ).grid(row=10, column=0, sticky="w", padx=4, pady=(2, 4))

            block.grid_columnconfigure(6, weight=1)
            block.grid_columnconfigure(1, weight=1)

            row_info["block"] = block
            row_info["xO_var"] = xv_O
            row_info["gO_var"] = gv_O
            row_info["xA_var"] = xv_A
            row_info["gA_var"] = gv_A
            row_info["xO_test_var"] = xv_O_test
            row_info["gO_test_var"] = gv_O_test
            row_info["xA_test_var"] = xv_A_test
            row_info["gA_test_var"] = gv_A_test
            row_info["Ki_var"] = Ki_var
            row_info["basis_var"] = basis_var
            row_info["deg_var"] = deg_var
            row_info["A_widgets"] = [
                lblA1, entA1, btnA1,
                lblA2, entA2, btnA2,
                ent_xA_test, btn_xA_test,
                ent_gA_test, btn_gA_test
            ]

            self.cov_rows.append(row_info)

        self._toggle_A_fields()

    def _toggle_A_fields(self):
        mode = self.mode_var.get()
        robust = (mode == "robust")

        for w in getattr(self, "_yA_widgets", []):
            if robust:
                w.grid()
            else:
                w.grid_remove()

        for row in self.cov_rows:
            for w in row.get("A_widgets", []):
                if robust:
                    w.grid()
                else:
                    w.grid_remove()

    def _update_mode_widgets(self):
        mode = self.mode_var.get()

        if mode == "robust":
            try:
                gamma = float(self.gamma_var.get())
                if gamma < 0:
                    raise ValueError
            except Exception:
                self.gamma_var.set("1.0")

        if mode == "robust":
            self.gamma_label.grid()
            self.gamma_entry.grid()
            self.gamma_plot_max_label.grid()
            self.gamma_plot_max_entry.grid()
        else:
            self.gamma_label.grid_remove()
            self.gamma_entry.grid_remove()
            self.gamma_plot_max_label.grid_remove()
            self.gamma_plot_max_entry.grid_remove()

        if mode == "synthetic":
            self.lambda_label.grid()
            self.lambda_entry.grid()
        else:
            self.lambda_label.grid_remove()
            self.lambda_entry.grid_remove()

        self._toggle_A_fields()
    def _update_y_basis_mode(self):
        """
        Enable/disable Y custom-basis widgets depending on FPCA/custom.
        """
        if self.y_basis_mode.get() == "fpca":
            self.y_basis_menu.configure(state="disabled")
            self.y_bs_entry.configure(state="disabled")
        else:
            self.y_basis_menu.configure(state="normal")
            self.y_bs_entry.configure(state="normal")
    # ---------------- RUN ----------------
    def _plot_fpca_X(self, x_var, grid_var):
        """
        Plotta FPCA-basis för en kovariat X^(i) utifrån X_O och grid_X_O.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        x_path = x_var.get()
        g_path = grid_var.get()

        if not x_path or not g_path:
            messagebox.showerror("Error",
                                 "X_O file and grid_X_O must be set to plot FPCA basis.")
            return

        try:
            X = load_array_from_csv(x_path, expect_1d=False)
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror("Error",
                                 f"Failed to load X/grid for FPCA: {e}")
            return

        plot_fpca_basis(X, grid, title=f"FPCA basis for {x_path}")

    def _plot_fpca_Y(self):
        """
        Plotta FPCA-basis för Y (endast när Y är funktionell).
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        if self.target_type.get() != "functional":
            messagebox.showerror("Error",
                                 "FPCA for Y is only defined for functional Y.")
            return

        y_path = self.y_O_file_var.get()
        g_path = self.grid_y_O_file_var.get()

        if not y_path or not g_path:
            messagebox.showerror("Error",
                                 "Y_O file and grid_Y_O must be set to plot FPCA basis for Y.")
            return

        try:
            Y = load_array_from_csv(y_path, expect_1d=False)
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror("Error",
                                 f"Failed to load Y/grid for FPCA: {e}")
            return

        plot_fpca_basis(Y, grid, title="FPCA basis for Y")
    
    def _plot_fpca_scree_X(self, x_var, grid_var):
        """
        Scree-plot för en kovariat X^(i) baserat på X_O och grid_X_O.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        x_path = x_var.get()
        g_path = grid_var.get()

        if not x_path or not g_path:
            messagebox.showerror(
                "Error",
                "X_O file and grid_X_O must be set to show FPCA scree plot."
            )
            return

        try:
            X = load_array_from_csv(x_path, expect_1d=False)
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load X/grid for FPCA scree plot: {e}"
            )
            return

        plot_fpca_scree(X, grid, title=x_path)

    def _fpca_scores_X(self, x_var_O, g_var_O, x_var_A=None, g_var_A=None):
        """
        Plot FPCA-scores för en kovariat:
        - O-miljön: X_O
        - A-miljön: X_A (om satt)
        - WR-miljön: √γ · X_A (om A finns och γ > 0)

        Allt plottas i samma FPCA-rum med interaktiva knappar.
        """
        x_path_O = x_var_O.get()
        g_path_O = g_var_O.get()
        if not x_path_O or not g_path_O:
            messagebox.showerror("Error",
                                 "X_O and grid_X_O required.")
            return

        import numpy as np

        # O-environment
        X_O = load_array_from_csv(x_path_O, expect_1d=False)
        grid_O = load_array_from_csv(g_path_O, expect_1d=True)

        curve_blocks = [X_O]
        env_sizes = [X_O.shape[0]]
        env_labels = ["X_O (O)"]

        # A- och WR-environment if A-files exist
        if x_var_A is not None and g_var_A is not None:
            x_path_A = x_var_A.get()
            g_path_A = g_var_A.get()
            if x_path_A and g_path_A:
                X_A = load_array_from_csv(x_path_A, expect_1d=False)
                grid_A = load_array_from_csv(g_path_A, expect_1d=True)

                if X_A.shape[1] != X_O.shape[1]:
                    messagebox.showerror(
                        "Error",
                        "X_O and X_A must have the same number of grid points for FPCA scores."
                    )
                    return
                if grid_A.shape[0] != grid_O.shape[0] or not np.allclose(grid_A, grid_O):
                    messagebox.showerror(
                        "Error",
                        "grid_X_O and grid_X_A must be identical for FPCA scores."
                    )
                    return

                curve_blocks.append(X_A)
                env_sizes.append(X_A.shape[0])
                env_labels.append("X_A (A)")

                # Worst-risk-environment via √γ · X_A
                try:
                    gamma_val = float(self.gamma_var.get())
                except Exception:
                    gamma_val = 0.0
                if gamma_val > 0:
                    X_WR = np.sqrt(gamma_val) * X_A
                    curve_blocks.append(X_WR)
                    env_sizes.append(X_WR.shape[0])
                    env_labels.append("WR (√γ·X_A)")

        curves_all = np.vstack(curve_blocks)

        self._plot_fpca_scores_generic(
            curves_all,
            grid_O,
            "FPCA score scatter — X",
            env_sizes=env_sizes,
            env_labels=env_labels,
        )

    def _plot_fpca_scree_Y(self):
        """
        Scree-plot för Y (endast när Y är funktionell).
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        if self.target_type.get() != "functional":
            messagebox.showerror(
                "Error",
                "FPCA scree plot for Y is only defined for functional Y."
            )
            return

        y_path = self.y_O_file_var.get()
        g_path = self.grid_y_O_file_var.get()

        if not y_path or not g_path:
            messagebox.showerror(
                "Error",
                "Y_O file and grid_Y_O must be set to show FPCA scree plot for Y."
            )
            return

        try:
            Y = load_array_from_csv(y_path, expect_1d=False)
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load Y/grid for FPCA scree plot: {e}"
            )
            return

        plot_fpca_scree(Y, grid, title="Y")

    def _plot_custom_basis_generic(self, grid, basis_type, K, degree, title):
        """
        Plotta en "custom" bas (Cosine, Sine, Fourier, Polynomial, B-spline, Morlet)
        på ett givet grid, med samma definitioner/normalisering som i logic.py.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        import numpy as np
        from matplotlib import pyplot as plt

        grid = np.asarray(grid, dtype=float)
        if grid.size < 2:
            messagebox.showerror("Error", "Grid must have at least 2 points.")
            return

        try:
            K_int = int(K)
            if K_int <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", f"Invalid K = {K!r} for basis.")
            return

        basis_type = basis_type.strip()

        if basis_type == "FPCA":
            messagebox.showerror(
                "Error",
                "Custom basis plot is only defined for analytic bases "
                "(Cosine, Sine, Fourier, Polynomial, B-spline, Morlet). "
                "Use 'Plot FPCA basis' for FPCA."
            )
            return

        try:
            if basis_type == "Cosine":
                omega = omega_for_grid(grid, K_int)
                phi = evaluate_cosine_basis(grid, omega)
            else:
                # degree used only for B-spline, ignored otherwise
                phi = evaluate_basis_family(
                    grid,
                    basis_type,
                    K_int,
                    omega=None,
                    degree=degree,
                )
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to build {basis_type} basis: {e}"
            )
            return

        # phi has shape (K, m)
        fig, ax = plt.subplots(figsize=(8, 5))
        for k in range(phi.shape[0]):
            ax.plot(grid, phi[k, :], linewidth=1.2, alpha=0.9)

        ax.set_xlabel("t")
        ax.set_ylabel("basis value")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        plt.show()

    def _plot_custom_basis_X(self, grid_var, basis_var, Ki_var, deg_var, cov_name):
        """
        Plotta vald basis för en kovariat X^(i), baserad på:
        - grid_X_O
        - Basis-valet i rullistan
        - K_i
        - B-spline degree (om relevant)
        """
        g_path = grid_var.get()
        if not g_path:
            messagebox.showerror(
                "Error",
                "grid_X_O must be set to plot custom basis for X."
            )
            return

        try:
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load grid_X_O for custom basis: {e}"
            )
            return

        basis_type = basis_var.get()
        K = Ki_var.get()
        degree = deg_var.get()

        title = f"Custom {basis_type} basis for {cov_name}"
        self._plot_custom_basis_generic(
            grid=grid,
            basis_type=basis_type,
            K=K,
            degree=degree,
            title=title,
        )

    def _plot_custom_basis_Y(self):
        """
        Plotta vald Y-basis (endast när:
        - target_type = functional
        - Y basis mode = 'custom'
        - basis_type != FPCA
        ) på grid_Y_O.
        """
        if self.target_type.get() != "functional":
            messagebox.showerror(
                "Error",
                "Custom Y basis is only defined for functional Y."
            )
            return

        if self.y_basis_mode.get() != "custom":
            messagebox.showerror(
                "Error",
                "Y basis mode is set to FPCA. "
                "Switch to 'Custom' to plot an analytic Y basis."
            )
            return

        g_path = self.grid_y_O_file_var.get()
        if not g_path:
            messagebox.showerror(
                "Error",
                "grid_Y_O must be set to plot custom Y basis."
            )
            return

        try:
            grid = load_array_from_csv(g_path, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load grid_Y_O for custom basis: {e}"
            )
            return

        basis_type = self.y_basis_var.get()
        K = self.k_y_var.get()
        degree = self.y_bs_degree_var.get()

        title = f"Custom {basis_type} basis for Y"
        self._plot_custom_basis_generic(
            grid=grid,
            basis_type=basis_type,
            K=K,
            degree=degree,
            title=title,
        )


    def _fpca_scores_Y(self):
        """
        Plot FPCA-scores för Y:
        - Y^O
        - Y^A (om satt)
        - Y^WR = √γ · Y^A (om A finns och γ > 0)
        """
        if self.target_type.get() != "functional":
            messagebox.showerror("Error",
                                 "FPCA scores for Y require functional Y.")
            return

        y_path_O = self.y_O_file_var.get()
        g_path_O = self.grid_y_O_file_var.get()
        if not y_path_O or not g_path_O:
            messagebox.showerror("Error",
                                 "Y_O file and grid_Y_O must be set.")
            return

        import numpy as np

        Y_O = load_array_from_csv(y_path_O, expect_1d=False)
        self.last_muY = np.mean(Y_O, axis=0)
        grid_O = load_array_from_csv(g_path_O, expect_1d=True)

        curve_blocks = [Y_O]
        env_sizes = [Y_O.shape[0]]
        env_labels = ["Y^O (O)"]

        # A- och WR-miljö om Y_A finns
        y_path_A = self.y_A_file_var.get()
        g_path_A = self.grid_y_A_file_var.get()
        if y_path_A and g_path_A:
            Y_A = load_array_from_csv(y_path_A, expect_1d=False)
            grid_A = load_array_from_csv(g_path_A, expect_1d=True)

            if Y_A.shape[1] != Y_O.shape[1]:
                messagebox.showerror(
                    "Error",
                    "Y_O and Y_A must have the same number of grid points for FPCA scores."
                )
                return
            if grid_A.shape[0] != grid_O.shape[0] or not np.allclose(grid_A, grid_O):
                messagebox.showerror(
                    "Error",
                    "grid_Y_O and grid_Y_A must be identical for FPCA scores."
                )
                return

            curve_blocks.append(Y_A)
            env_sizes.append(Y_A.shape[0])
            env_labels.append("Y^A (A)")

            try:
                gamma_val = float(self.gamma_var.get())
            except Exception:
                gamma_val = 0.0
            if gamma_val > 0:
                Y_WR = np.sqrt(gamma_val) * Y_A
                curve_blocks.append(Y_WR)
                env_sizes.append(Y_WR.shape[0])
                env_labels.append("Y^WR (√γ·Y^A)")

        curves_all = np.vstack(curve_blocks)

        self._plot_fpca_scores_generic(
            curves_all,
            grid_O,
            "FPCA score scatter — Y",
            env_sizes=env_sizes,
            env_labels=env_labels,
        )

    def _plot_fpca_scores_generic(self, curves_all, grid, title, env_sizes, env_labels):
        """
        Ny gemensam FPCA-scoreplot för X och Y.
        – Plottar O / A / WR i samma FPCA-rum
        – Lägger in checkbuttons för att toggla varje miljö
        – Påverkar INTE regressionens plottar
        """

        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        import numpy as np
        from matplotlib import pyplot as plt
        from matplotlib.widgets import CheckButtons

        # ----- FPCA -----
        try:
            eigvals, eigfuncs, scores = fpca(curves_all, grid)
        except Exception as e:
            messagebox.showerror("Error", f"FPCA failed: {e}")
            return

        scores = np.asarray(scores)
        if scores.ndim != 2 or scores.shape[1] < 2:
            messagebox.showerror("Error", "Need at least 2 FPCA components.")
            return

        # ----- Dela upp scores per miljö -----
        idx = 0
        score_blocks = []
        for n in env_sizes:
            block = scores[idx: idx + n]
            score_blocks.append(block)
            idx += n

        # ----- Plot -----
        fig, ax = plt.subplots(figsize=(10, 6))

        artists = []
        labels_list = []
        for block, label, color, marker in zip(score_blocks,
                                               env_labels,
                                               ["blue", "orange", "black"],
                                               ["o", "x", "+"]):
            if block is None or len(block) == 0:
                continue
            h = ax.scatter(block[:, 0], block[:, 1],
                           alpha=0.7,
                           color=color,
                           marker=marker,
                           label=label)
            artists.append(h)
            labels_list.append(label)

        ax.set_xlabel("score 1")
        ax.set_ylabel("score 2")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # --- INTERAKTIVA CHECKBUTTONS UTANFÖR PLOTTEN ---
        fig.subplots_adjust(right=0.78)

        # Placera widgets UTANFÖR ritytan
        rax = fig.add_axes([0.80, 0.30, 0.15, 0.25])
        check = CheckButtons(rax, labels_list, [True] * len(labels_list))

        # Gör rutan transparent
        for spine in rax.spines.values():
            spine.set_edgecolor("none")
        rax.patch.set_alpha(0.1)

        # Toggle-funktion
        def toggle(label):
            idx = labels_list.index(label)
            art = artists[idx]
            art.set_visible(not art.get_visible())
            fig.canvas.draw_idle()

        check.on_clicked(toggle)

        plt.show()   # block=True, default

    def _fpca_reconstruct_X(self, x_var_O, g_var_O, x_var_A, g_var_A):
        """
        FPCA-rekonstruktion för en kovariat X^(i):

        – Bygger O-, A- och WR-miljö (om A + γ>0 finns)
        – Kör FPCA på den hopslagna matrisen
        – Rekonstruerar INDEX i (valt av användaren) med K komponenter
        – Plottar original + rekonstruktion för O/A/WR i samma figur
          med checkbuttons för att toggla miljöerna.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        import numpy as np

        x_path_O = x_var_O.get()
        g_path_O = g_var_O.get()
        if not x_path_O or not g_path_O:
            messagebox.showerror(
                "Error",
                "X_O and grid_X_O required for FPCA reconstruction."
            )
            return

        try:
            X_O = load_array_from_csv(x_path_O, expect_1d=False)
            grid_O = load_array_from_csv(g_path_O, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load X_O/grid_X_O for FPCA reconstruction: {e}"
            )
            return

        curve_blocks = [X_O]
        env_labels = ["X_O (O)"]

        # A- och WR-miljö om A-filer finns
        if x_var_A is not None and g_var_A is not None:
            x_path_A = x_var_A.get()
            g_path_A = g_var_A.get()
            if x_path_A and g_path_A:
                try:
                    X_A = load_array_from_csv(x_path_A, expect_1d=False)
                    grid_A = load_array_from_csv(g_path_A, expect_1d=True)
                except Exception as e:
                    messagebox.showerror(
                        "Error",
                        f"Failed to load X_A/grid_X_A for FPCA reconstruction: {e}"
                    )
                    return

                if X_A.shape[1] != X_O.shape[1]:
                    messagebox.showerror(
                        "Error",
                        "X_O and X_A must have the same number of grid points for FPCA reconstruction."
                    )
                    return
                if grid_A.shape[0] != grid_O.shape[0] or not np.allclose(grid_A, grid_O):
                    messagebox.showerror(
                        "Error",
                        "grid_X_O and grid_X_A must be identical for FPCA reconstruction."
                    )
                    return

                curve_blocks.append(X_A)
                env_labels.append("X_A (A)")

                # Worst-risk-miljö via √γ · X_A
                try:
                    gamma_val = float(self.gamma_var.get())
                except Exception:
                    gamma_val = 0.0
                if gamma_val > 0.0:
                    X_WR = np.sqrt(gamma_val) * X_A
                    curve_blocks.append(X_WR)
                    env_labels.append("WR (√γ·X_A)")

        self._plot_fpca_reconstruction_generic(
            curve_blocks,
            grid_O,
            title="FPCA reconstruction — X",
            env_labels=env_labels,
        )

    def _fpca_reconstruct_Y(self):
        """
        FPCA-rekonstruktion för Y (endast funktionell Y):

        – Y^O (alltid)
        – Y^A och Y^WR (om robust-data och γ>0 finns)
        – Samma logik som för X.
        """
        if self.target_type.get() != "functional":
            messagebox.showerror(
                "Error",
                "FPCA reconstruction for Y requires functional Y."
            )
            return

        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        import numpy as np

        y_path_O = self.y_O_file_var.get()
        g_path_O = self.grid_y_O_file_var.get()
        if not y_path_O or not g_path_O:
            messagebox.showerror(
                "Error",
                "Y_O file and grid_Y_O must be set for FPCA reconstruction."
            )
            return

        try:
            Y_O = load_array_from_csv(y_path_O, expect_1d=False)
            grid_O = load_array_from_csv(g_path_O, expect_1d=True)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to load Y_O/grid_Y_O for FPCA reconstruction: {e}"
            )
            return

        curve_blocks = [Y_O]
        env_labels = ["Y^O (O)"]

        # A-/WR-miljö om de finns
        y_path_A = self.y_A_file_var.get()
        g_path_A = self.grid_y_A_file_var.get()
        if y_path_A and g_path_A:
            try:
                Y_A = load_array_from_csv(y_path_A, expect_1d=False)
                grid_A = load_array_from_csv(g_path_A, expect_1d=True)
            except Exception as e:
                messagebox.showerror(
                    "Error",
                    f"Failed to load Y_A/grid_Y_A for FPCA reconstruction: {e}"
                )
                return

            if Y_A.shape[1] != Y_O.shape[1]:
                messagebox.showerror(
                    "Error",
                    "Y_O and Y_A must have the same number of grid points for FPCA reconstruction."
                )
                return
            if grid_A.shape[0] != grid_O.shape[0] or not np.allclose(grid_A, grid_O):
                messagebox.showerror(
                    "Error",
                    "grid_Y_O and grid_Y_A must be identical for FPCA reconstruction."
                )
                return

            curve_blocks.append(Y_A)
            env_labels.append("Y^A (A)")

            try:
                gamma_val = float(self.gamma_var.get())
            except Exception:
                gamma_val = 0.0
            if gamma_val > 0.0:
                Y_WR = np.sqrt(gamma_val) * Y_A
                curve_blocks.append(Y_WR)
                env_labels.append("Y^WR (√γ·Y^A)")

        self._plot_fpca_reconstruction_generic(
            curve_blocks,
            grid_O,
            title="FPCA reconstruction — Y",
            env_labels=env_labels,
        )

    def _plot_fpca_reconstruction_generic(self, curve_blocks, grid, title, env_labels):
        """
        Gemensam rekonstruktionsplot för X/Y:

        – Kör FPCA på alla miljöer ihop
        – Låt användaren välja observationsindex i (1..min_n)
        – Rekonstruerar den kurvan med K komponenter (automatiskt valt)
        – Plottar original + rekonstruktion för varje miljö
          (O, A, WR) i samma figur.

        Checkbuttons styr VISIBILITETEN per miljö:
        klick på t.ex. 'X_A (A)' slår av/på både original och rekonstruktion.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        import numpy as np
        from matplotlib import pyplot as plt
        from matplotlib.widgets import CheckButtons

        # Filtrera bort ev. tomma block
        non_empty_blocks = []
        non_empty_labels = []
        for block, lab in zip(curve_blocks, env_labels):
            if block is not None and block.size > 0:
                non_empty_blocks.append(np.asarray(block))
                non_empty_labels.append(lab)

        if len(non_empty_blocks) == 0:
            messagebox.showerror("Error", "No curves available for FPCA reconstruction.")
            return

        # Välj index i som finns i alla miljöer vi vill plotta
        min_n = min(block.shape[0] for block in non_empty_blocks)
        if min_n == 0:
            messagebox.showerror("Error", "All environments are empty.")
            return

        idx_1based = simpledialog.askinteger(
            "Select curve index",
            f"Reconstruct curve index i (1..{min_n}) in each environment.",
            minvalue=1,
            maxvalue=min_n,
            parent=self.master,
        )
        if idx_1based is None:
            # Avbrutet av användaren
            return
        i = idx_1based - 1

        # Stacka allt för FPCA
        curves_all = np.vstack(non_empty_blocks)

        try:
            eigvals, eigfuncs, scores = fpca(curves_all, grid)
        except Exception as e:
            messagebox.showerror("Error", f"FPCA failed during reconstruction: {e}")
            return

        scores = np.asarray(scores)
        if scores.ndim != 2 or scores.shape[1] < 1:
            messagebox.showerror("Error", "FPCA returned invalid score matrix.")
            return

        Kmax = scores.shape[1]
        # Välj ett "rimligt" antal komponenter för rekonstruktion
        # t.ex.  min(10, Kmax)
        K_recon = min(10, Kmax)

        fig, ax = plt.subplots(figsize=(10, 6))

        artists_groups = []
        labels_groups = []

        offset = 0
        color_cycle = ["blue", "orange", "green", "purple"]
        for block, label, color in zip(non_empty_blocks,
                                       non_empty_labels,
                                       color_cycle):
            n_env = block.shape[0]
            if i >= n_env:
                # borde inte hända pga min_n, men säkra ändå
                offset += n_env
                continue

            idx_global = offset + i
            offset += n_env

            original = block[i, :]

            coeffs = scores[idx_global, :K_recon]
            phi_k = eigfuncs[:K_recon, :]
            recon = coeffs @ phi_k

            rmse = float(np.sqrt(np.mean((original - recon) ** 2)))

            h_orig, = ax.plot(
                grid,
                original,
                "-",
                linewidth=1.7,
                color=color,
                label=f"{label} original",
            )
            h_rec, = ax.plot(
                grid,
                recon,
                "--",
                linewidth=1.5,
                color=color,
                alpha=0.9,
                label=f"{label} recon (K={K_recon}, RMSE={rmse:.3g})",
            )

            artists_groups.append((h_orig, h_rec))
            labels_groups.append(label)

        if not artists_groups:
            messagebox.showerror(
                "Error",
                "No valid environment had the requested index for reconstruction.",
            )
            return

        ax.set_xlabel("t")
        ax.set_ylabel("value")
        ax.set_title(f"{title} (index i = {idx_1based}, K = {K_recon})")
        ax.grid(True, alpha=0.3)

        # Autoscale med lite marginal
        all_vals = []
        for (h_orig, h_rec) in artists_groups:
            all_vals.append(h_orig.get_ydata())
            all_vals.append(h_rec.get_ydata())
        all_vals = np.concatenate(all_vals)
        ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
        spread = ymax - ymin
        margin = 0.05 * (spread if spread > 1e-12 else 1.0)
        ax.set_ylim(ymin - margin, ymax + margin)

        # Checkbuttons per miljö (O, A, WR), styr båda kurvorna
        fig.subplots_adjust(right=0.78)
        rax = fig.add_axes([0.80, 0.30, 0.15, 0.25])
        check = CheckButtons(rax, labels_groups, [True] * len(labels_groups))

        for spine in rax.spines.values():
            spine.set_edgecolor("none")
        rax.patch.set_alpha(0.1)

        def toggle_env(label):
            idx = labels_groups.index(label)
            h_orig, h_rec = artists_groups[idx]
            vis = not h_orig.get_visible()
            h_orig.set_visible(vis)
            h_rec.set_visible(vis)
            fig.canvas.draw_idle()

        check.on_clicked(toggle_env)

        plt.show()
        
    def _append_results(self, s: str):
        """
        Append text to the Results box without clearing it.
        """
        if not hasattr(self, "results_box") or self.results_box is None:
            return
        self.results_box.insert("end", str(s))
        self.results_box.see("end")

    def _init_cv_vars(self):
        """
        Initialize tkinter variables for CV settings.
        Call from __init__ after tk.Tk() root exists.
        """
        # Mode toggle: 0 = manual, 1 = CV
        self.use_cv_var = tk.IntVar(value=0)

        self.cv_folds_var = tk.StringVar(value="5")
        self.cv_shuffle_var = tk.IntVar(value=1)
        self.cv_seed_var = tk.StringVar(value="42")

        # Relevant for robust CV splitting; harmless in other modes.
        self.cv_stratify_var = tk.IntVar(value=1)

    def _get_cv_settings(self):
        """
        Parse/validate CV settings from GUI vars.
        Returns dict with keys: F, shuffle, seed, stratify.
        """
        if not hasattr(self, "cv_folds_var"):
            raise ValueError("_get_cv_settings: CV variables not initialized. Call _init_cv_vars first.")

        try:
            F = int(str(self.cv_folds_var.get()).strip())
        except Exception:
            raise ValueError("CV settings: '#folds' must be an integer.")
        if F < 2:
            raise ValueError("CV settings: '#folds' must be >= 2.")

        shuffle = bool(int(self.cv_shuffle_var.get()))
        try:
            seed = int(str(self.cv_seed_var.get()).strip())
        except Exception:
            raise ValueError("CV settings: 'seed' must be an integer.")

        stratify = bool(int(self.cv_stratify_var.get()))
        return {"F": F, "shuffle": shuffle, "seed": seed, "stratify": stratify}

    def run_regression(self):
        text = ""
        cv_header = ""
        try:
            p = int(self.p_var.get())
            if p <= 0:
                raise ValueError("p must be positive.")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid p: {e}")
            return
        # Parse score cutoffs 

        tol_by_covariate = {}
        for i, v in enumerate(self.cov_score_cutoff_vars):
            try:
                tol_i = float(v.get())
                if tol_i < 0:
                    raise ValueError
            except Exception:
                messagebox.showerror("Error", f"Cutoff for Covariate {i+1} must be a nonnegative number (example: 1e-10).")
                return
            tol_by_covariate[i] = tol_i

        # Store for later integration with logic.py
        self.tol_mode = "relative"
        self.tol_target = 0.0
        self.tol_by_covariate = tol_by_covariate
        mode = self.mode_var.get()
        target_type = self.target_type.get()
                # SAFETY CHECK: Scalar Y must NOT be a functional matrix.
        # Prevents shape mismatch
        if target_type == "scalar":
            try:
                y_temp = load_array_from_csv(self.y_O_file_var.get())
                y = np.asarray(y_temp)

                if y.ndim == 2 and y.shape[1] == 1:
                    y = y[:, 0]   # <-- flatten column vector
                if y.ndim != 1:
                    messagebox.showerror(
                        "Error",
                        "Scalar Y selected, but the Y file appears to be functional "
                        "(multiple columns).\n\n"
                        "Switch to 'Functional Y' or load a 1D vector for Y."
                    )
                    return
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load Y: {e}")
                return
        gamma = None
        lam = None
        if mode == "robust":
            try:
                gamma = float(self.gamma_var.get())
                if gamma < 0:
                    raise ValueError
            except Exception:
                messagebox.showerror("Error", "Gamma must be a real number with γ ≥ 0.")
                return
        elif mode == "synthetic":
            try:
                lam = float(self.lambda_var.get())
            except Exception:
                messagebox.showerror("Error", "Lambda must be a real number.")
                return

        if not self.y_O_file_var.get():
            messagebox.showerror("Error", "Y_O file missing.")
            return

        if target_type == "scalar":
            Y_O = load_array_from_csv(self.y_O_file_var.get(),
                                      expect_1d=True)
            Y_A = None
            grid_Y_O = None
            grid_Y_A = None
            if mode == "robust":
                if not self.y_A_file_var.get():
                    messagebox.showerror("Error", "Y_A file missing in robust mode.")
                    return
                Y_A = load_array_from_csv(self.y_A_file_var.get(),
                                          expect_1d=True)
            elif mode == "synthetic":
                Y_A = Y_O.copy()
        else:
            if not self.grid_y_O_file_var.get():
                messagebox.showerror("Error", "grid_Y_O missing for functional Y.")
                return
            Y_O = load_array_from_csv(self.y_O_file_var.get(),
                                      expect_1d=False)
            self.last_muY = np.mean(Y_O, axis=0)
            grid_Y_O = load_array_from_csv(self.grid_y_O_file_var.get(),
                                           expect_1d=True)
            grid_Y_O = load_array_from_csv(self.grid_y_O_file_var.get(),
                                           expect_1d=True)
            # ------------------------------------------------------------
            # CV for K_Y (Y-only): choose K_Y before any regression / beta / X
            # ------------------------------------------------------------
            if hasattr(self, "use_cv_var") and int(self.use_cv_var.get()) == 1:
                try:
                    cv = self._get_cv_settings()
                except Exception as e:
                    messagebox.showerror("Error", f"Invalid CV settings: {e}")
                    return

                # Determine Y basis config (matches later parsing logic)
                if self.y_basis_mode.get() == "fpca":
                    basis_y_cv = "FPCA"
                    d_y_cv = None
                else:
                    basis_y_cv = self.y_basis_var.get()
                    if basis_y_cv == "B-spline":
                        try:
                            d_y_cv = int(self.y_bs_degree_var.get())
                            if d_y_cv < 0:
                                raise ValueError
                        except Exception:
                            messagebox.showerror("Error", "Invalid B-spline degree for Y.")
                            return
                    else:
                        d_y_cv = None

                try:
                    Ky_star, ky_log = cv_select_Ky_yonly(
                        Y_O, grid_Y_O,
                        basis_y=basis_y_cv,
                        degree_y=d_y_cv,
                        F=cv["F"],
                        shuffle=cv["shuffle"],
                        seed=cv["seed"],
                    )
                except Exception as e:
                    messagebox.showerror("Error", f"CV for K_Y failed: {e}")
                    return

                # Update GUI variable so later K_y parsing picks up Ky_star
                self.k_y_var.set(str(Ky_star))
                try:
                    self._append_results(f"[CV] Selected K_Y* = {Ky_star}\n")
                except Exception:
                    pass
                # Add a short CV log to the output text
                cv_header += "[CV] K_Y selected from Y-only CV\n"
                cv_header += f"  F={cv['F']} shuffle={cv['shuffle']} seed={cv['seed']}\n"
                cv_header += f"  Ky_max={ky_log.get('Ky_max')} (grid={ky_log.get('Ky_max_grid')}, sample={ky_log.get('Ky_max_sample')}, fpca={ky_log.get('Ky_max_fpca')})\n"
                cv_header += f"  Selected K_Y* = {Ky_star}\n\n"
                # --------------------------------------------------

            Y_A = None
            grid_Y_A = None
            if mode == "robust":
                if not self.y_A_file_var.get():
                    messagebox.showerror("Error", "Y_A file missing in robust mode.")
                    return
                if not self.grid_y_A_file_var.get():
                    messagebox.showerror("Error", "grid_Y_A missing in robust mode.")
                    return
                Y_A = load_array_from_csv(self.y_A_file_var.get(),
                                          expect_1d=False)
                grid_Y_A = load_array_from_csv(self.grid_y_A_file_var.get(),
                                               expect_1d=True)
            elif mode == "synthetic":
                Y_A = Y_O.copy()
                grid_Y_A = grid_Y_O

        X_O_list = []
        grid_X_O_list = []
        X_A_list = []
        grid_X_A_list = []
        K_list = []
        basis_list = []
        degree_list = []

        if len(self.cov_rows) != p:
            messagebox.showerror(
                "Error",
                "Covariate widgets out of sync. Click 'Update covariates'."
            )
            return

        for i, row in enumerate(self.cov_rows):
            xO_path = row["xO_var"].get()
            gO_path = row["gO_var"].get()
            if not xO_path or not gO_path:
                messagebox.showerror("Error", f"X_O and grid_X_O missing for covariate {i+1}.")
                return
            Xi_O = load_array_from_csv(xO_path, expect_1d=False)
            gi_O = load_array_from_csv(gO_path, expect_1d=True)
            X_O_list.append(Xi_O)
            grid_X_O_list.append(gi_O)

            if mode == "robust":
                xA_path = row["xA_var"].get()
                gA_path = row["gA_var"].get()
                if not xA_path or not gA_path:
                    messagebox.showerror("Error", f"X_A and grid_X_A missing for covariate {i+1} in robust mode.")
                    return
                Xi_A = load_array_from_csv(xA_path, expect_1d=False)
                gi_A = load_array_from_csv(gA_path, expect_1d=True)
                X_A_list.append(Xi_A)
                grid_X_A_list.append(gi_A)

            try:
                Ki = int(row["Ki_var"].get())
                if Ki <= 0:
                    raise ValueError
            except Exception:
                messagebox.showerror("Error", f"Invalid K_i for covariate {i+1}.")
                return
            K_list.append(Ki)

            basis_type = row["basis_var"].get()
            basis_list.append(basis_type)

            deg_val = row["deg_var"].get()
            if basis_type == "B-spline":
                try:
                    d_i = int(deg_val)
                    if d_i < 0:
                        raise ValueError
                except Exception:
                    messagebox.showerror("Error", f"Invalid B-spline degree for covariate {i+1}.")
                    return
            else:
                d_i = None
            degree_list.append(d_i)
        # Store last model covariate basis config for prediction
        self.last_K_list = list(K_list)
        self.last_basis_list = list(basis_list)
        self.last_degree_list = list(degree_list)
        if mode == "synthetic":
            X_A_list = build_synthetic_eigendirection_shift(X_O_list, lam)
            grid_X_A_list = [g.copy() for g in grid_X_O_list]

        if target_type == "functional":
            try:
                K_y = int(self.k_y_var.get())
                if K_y <= 0:
                    raise ValueError
            except Exception:
                messagebox.showerror("Error", "Invalid K_Y (must be positive integer).")
                return

            # FPCA / Custom-mode
            if self.y_basis_mode.get() == "fpca":
                basis_y = "FPCA"
                d_y = None
            else:
                basis_y = self.y_basis_var.get()
                if basis_y == "B-spline":
                    try:
                        d_y = int(self.y_bs_degree_var.get())
                        if d_y < 0:
                            raise ValueError
                    except Exception:
                        messagebox.showerror("Error", "Invalid B-spline degree for Y.")
                        return
                else:
                    d_y = None
        else:
            K_y = 0
            basis_y = None
            d_y = None
        # --- store last model config for prediction ---
        self.last_K_list = list(K_list)
        self.last_basis_list = list(basis_list)
        self.last_degree_list = list(degree_list)

        self.last_K_y = int(K_y)
        self.last_basis_y = basis_y
        self.last_degree_y = d_y
        try:
            # --------------------------------------------------
            # CV for K_X (regression CV)  [MUST be after X_* lists are built]
            # --------------------------------------------------
            use_cv = bool(hasattr(self, "use_cv_var") and int(self.use_cv_var.get()) == 1)

            if use_cv:
                try:
                    cv = self._get_cv_settings()
                except Exception as e:
                    messagebox.showerror("Error", f"Invalid CV settings: {e}")
                    return

                # For synthetic mode: ensure we have an A-environment for the *final* fit.
                # (CV itself is handled inside cv_select_Kx_regression.)
                if mode == "synthetic":
                    # Build synthetic A from full O for the final refit after Kx is selected
                    X_A_list = build_synthetic_eigendirection_shift(X_O_list, lam)
                    grid_X_A_list = [g.copy() for g in grid_X_O_list]

                try:
                    Kx_star, kx_log = cv_select_Kx_regression(
                        mode=mode,
                        target_type=target_type,
                        X_O_list=X_O_list,
                        grid_X_O_list=grid_X_O_list,
                        Y_O=Y_O,
                        grid_Y_O=(grid_Y_O if target_type == "functional" else None),
                        X_A_list=(X_A_list if mode in ("robust", "synthetic") else None),
                        grid_X_A_list=(grid_X_A_list if mode in ("robust", "synthetic") else None),
                        Y_A=(Y_A if mode in ("robust", "synthetic") else None),
                        grid_Y_A=(grid_Y_A if (mode in ("robust", "synthetic") and target_type == "functional") else None),
                        basis_list=basis_list,
                        degree_list=degree_list,
                        K_y=(K_y if target_type == "functional" else None),
                        basis_y=(basis_y if target_type == "functional" else None),
                        degree_y=(d_y if target_type == "functional" else None),
                        gamma=(gamma if mode == "robust" else 1.0),
                        F=cv["F"],
                        shuffle=cv["shuffle"],
                        seed=cv["seed"],
                        stratify_by_environment=cv.get("stratify_by_env", True),
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )
                except Exception as e:
                    messagebox.showerror("Error", f"CV for K_X failed: {e}")
                    return

                # Apply selected Kx to all covariates
                # BUT: FPCA requires  K <= min(n, m) per covariate.
                K_list = []
                for j in range(len(X_O_list)):
                    Kj = int(Kx_star)

                    if str(basis_list[j]).strip().lower() == "fpca":
                        Xj = np.asarray(X_O_list[j])
                        if Xj.ndim != 2:
                            raise ValueError(
                                f"X_O for covariate {j+1} must be 2D (n,m); got shape {Xj.shape}."
                            )
                        n_j, m_j = Xj.shape
                        Kj = min(Kj, int(min(n_j, m_j)))

                    K_list.append(int(Kj))
                # ensure GUI state matches the trained model
                self.last_K_list = list(K_list)
                self.last_basis_list = list(basis_list)
                self.last_degree_list = list(degree_list)

                self.last_K_y = int(K_y)
                self.last_basis_y = basis_y
                self.last_degree_y = d_y
                cv_header += "[CV] K_X selected from regression CV\n"
                cv_header += f"  F={cv['F']} shuffle={cv['shuffle']} seed={cv['seed']}\n"
                cv_header += f"  Kx_max={kx_log.get('Kx_max')} (grid={kx_log.get('Kx_max_grid')}, sample={kx_log.get('Kx_max_sample')}, numeric={kx_log.get('Kx_max_numeric')})\n"
                cv_header += f"  Selected K_X* = {int(Kx_star)}  (applied to all covariates)\n\n"

            # If NOT using CV but mode is synthetic, we still must build A for the final fit.
            if (not use_cv) and (mode == "synthetic"):
                X_A_list = build_synthetic_eigendirection_shift(X_O_list, lam)
                grid_X_A_list = [g.copy() for g in grid_X_O_list]
            t0 = time.perf_counter()
            plot_data = None
            self.last_beta_scalar = None
            self.last_B = None
            self.last_beta_kernels = None
            self.last_grid_X_list = None
            self.last_grid_Y = None
            self.last_K_list = None
            if mode == "classical":
                if target_type == "scalar":
                    beta, info = classical_scalar_regression(
                        X_O_list, grid_X_O_list, Y_O,
                        K_list, basis_list, degree_list,
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )

                    text = self._format_scalar_output(beta, info,
                                                      mode="classical")
                    self.last_beta_scalar = beta
                    self.last_K_list = K_list
                    self.last_grid_X_list = grid_X_O_list
                    self.last_info = info
                    self.last_plot_data = plot_data
                else:
                    B, beta_kernels, info, plot_data = classical_functional_regression(
                        X_O_list, grid_X_O_list,
                        Y_O, grid_Y_O,
                        K_list, basis_list, degree_list,
                        K_y, basis_y, d_y
                    )

                    self.last_B = B
                    self.last_beta_kernels = beta_kernels
                    self.last_beta_kernels_O = beta_kernels
                    

                    self.last_K_list = K_list
                    self.last_grid_X_list = grid_X_O_list
                    self.last_grid_Y = grid_Y_O
                    self.last_info = info
                    self.last_plot_data = plot_data

            else:
                gamma_used = gamma if mode == "robust" else 1.0

                if target_type == "scalar":
                    if Y_A is None:
                        messagebox.showerror("Error", f"Y_A missing in {mode} scalar mode.")
                        return
                    beta, info = robust_scalar_worstrisk(
                        X_O_list, grid_X_O_list,
                        X_A_list, grid_X_A_list,
                        Y_O, Y_A,
                        K_list, basis_list, degree_list,
                        gamma_used,
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )

                    beta_O, _info_O = classical_scalar_regression(
                        X_O_list, grid_X_O_list, Y_O,
                        K_list, basis_list, degree_list,
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )

                    beta_A, _info_A = classical_scalar_regression(
                        X_A_list, grid_X_A_list, Y_A,
                        K_list, basis_list, degree_list,
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )


                    self.last_beta_O = beta_O
                    self.last_beta_A = beta_A
                    self.last_beta_WR = beta
                    if mode == "synthetic":
                        info["lambda"] = lam
                    text = self._format_scalar_output(beta, info,
                                                      mode=mode)
                    self.last_info = info
                    self.last_plot_data = plot_data

                    self.last_beta_scalar = beta
                    self.last_K_list = K_list
                    self.last_grid_X_list = grid_X_O_list
                else:
                    if Y_A is None or grid_Y_A is None:
                        messagebox.showerror("Error", f"Y_A/grid_Y_A missing in {mode} functional mode.")
                        return
                    if not np.allclose(grid_Y_O, grid_Y_A):
                        messagebox.showerror(
                            "Error",
                            "Functional worst-risk mode requires grid_Y_O = grid_Y_A."
                        )
                        return
                    B, beta_kernels, info, plot_data = robust_functional_worstrisk(
                        X_O_list, grid_X_O_list,
                        X_A_list, grid_X_A_list,
                        Y_O, Y_A, grid_Y_O,
                        K_list, basis_list, degree_list,
                        K_y, basis_y, d_y,
                        gamma_used,
                        tol_mode=self.tol_mode,
                        tol_by_covariate=self.tol_by_covariate,
                    )
                    # --------------------------------------------------
                    # Ensure cross-environment coefficients exist for β diagnostics
                    # --------------------------------------------------
                    if info is None:
                        info = {}
                    # --- store Y-side objects needed downstream ---
                    try:
                        if "muY" in info:
                            self.last_muY = info["muY"]
                        if "phi_Y" in info:
                            self.last_phi_Y = info["phi_Y"]
                        if "basis_y" in info:
                            self.last_basis_y = info["basis_y"]
                        if "K_y" in info:
                            self.last_K_y = int(info["K_y"])
                        if "grid_Y" in info:
                            self.last_grid_Y = info["grid_Y"]
                    except Exception:
                        pass
                    ce = info.get("cross_env", None)

                    # If logic.py didn't supply cross_env, compute coefficients for diagnostics
                    if (
                        ce is None
                        or ("B_O" not in ce)
                        or ("B_A" not in ce)
                        or ("B_WR" not in ce)
                    ):
                        # Diagnostics-only:
                        # compute B_O from (X_O, Y_O) and B_A from (X_A, Y_A)
                        B_O_tmp, _kern_O, _info_O, _pd_O = classical_functional_regression(
                            X_O_list, grid_X_O_list,
                            Y_O, grid_Y_O,
                            K_list, basis_list, degree_list,
                            K_y, basis_y, d_y
                        )

                        B_A_tmp, _kern_A, _info_A, _pd_A = classical_functional_regression(
                            X_A_list, grid_X_A_list,
                            Y_A, grid_Y_O,
                            K_list, basis_list, degree_list,
                            K_y, basis_y, d_y
                        )

                        info["cross_env"] = {
                            "B_O": B_O_tmp,
                            "B_A": B_A_tmp,
                            "B_WR": B,
                            "B_O_method": _info_O.get("method", None),
                            "B_A_method": _info_A.get("method", None),
                        }

                    self.last_B = B
                    self.last_beta_kernels = beta_kernels
                    self.last_info = info
                    # --------------------------------------------------
                    # Sync GUI state for β diagnostics (functional robust)
                    # --------------------------------------------------
                    ce = self.last_info.get("cross_env", None)
                    if ce is not None:
                        self.last_beta_O = ce.get("B_O", None)
                        self.last_beta_A = ce.get("B_A", None)
                        self.last_beta_WR = ce.get("B_WR", None)

                    self.last_plot_data = plot_data
                    if mode == "synthetic":
                        info["lambda"] = lam
                    text = self._format_functional_output(B, info,
                                                          mode=mode)
                    self.last_B = B
                    self.last_beta_kernels = beta_kernels
                    self.last_K_list = K_list
                    self.last_grid_X_list = grid_X_O_list
                    self.last_grid_Y = grid_Y_O

            elapsed = time.perf_counter() - t0
            text += f"\nRuntime: {elapsed:.3f} seconds\n"
            if cv_header:
                text = cv_header + text
            self.results_box.delete("1.0", "end")
            self.results_box.insert("1.0", text)

            if target_type == "functional" and plot_data is not None:
                self._plot_functional_means(plot_data, mode)
                self._plot_scores(plot_data, mode)

        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Error", f"Regression failed: {e}")

    def _format_functional_output(self, B, info, mode="classical"):
        """
        Format functional regression output for the Results textbox.
        Additionally prints conditioning diagnostics when present.

        Expected keys (if available):
          - condition_number or condition (legacy)
          - cond_GO, cond_GA, cond_Gg (new)
          - optionally inside info["cross_env"]
        """
        import numpy as np

        B_arr = np.asarray(B)

        text = [f"Mode : {mode}"]

        if isinstance(info, dict):
            # Dimension / K_y
            if "dimension" in info:
                text.append(f"Dimension D: {info['dimension']}")
            elif "D" in info:
                text.append(f"Dimension D: {info['D']}")

            if "K_y" in info:
                text.append(f"K_y: {info['K_y']}")

            # ---- Conditioning diagnostics (top-level) ----
            # Legacy single number
            if "condition_number" in info:
                try:
                    text.append(f"Condition number: {float(info['condition_number']):.6g}")
                except Exception:
                    text.append(f"Condition number: {info['condition_number']}")
            elif "condition" in info:
                try:
                    text.append(f"Condition number: {float(info['condition']):.6g}")
                except Exception:
                    text.append(f"Condition number: {info['condition']}")

            # New detailed condition numbers
            has_any_cond = False
            for k in ("cond_GO", "cond_GA", "cond_Gg"):
                if k in info:
                    has_any_cond = True
                    break

            if has_any_cond:
                def _fmt(v):
                    try:
                        return f"{float(v):.6g}"
                    except Exception:
                        return str(v)

                if "cond_GO" in info:
                    text.append(f"cond(G_O): {_fmt(info['cond_GO'])}")
                if "cond_GA" in info:
                    text.append(f"cond(G_A): {_fmt(info['cond_GA'])}")
                if "cond_Gg" in info:
                    text.append(f"cond(G_gamma): {_fmt(info['cond_Gg'])}")

            
            ce = info.get("cross_env", None)
            if isinstance(ce, dict):
                
                has_any_ce_cond = False
                for k in ("cond_GO", "cond_GA", "cond_Gg"):
                    if k in ce:
                        has_any_ce_cond = True
                        break

                if has_any_ce_cond:
                    def _fmt(v):
                        try:
                            return f"{float(v):.6g}"
                        except Exception:
                            return str(v)

                    text.append("")  # visual separator
                    text.append("Cross-env conditioning:")
                    if "cond_GO" in ce:
                        text.append(f"cond(G_O): {_fmt(ce['cond_GO'])}")
                    if "cond_GA" in ce:
                        text.append(f"cond(G_A): {_fmt(ce['cond_GA'])}")
                    if "cond_Gg" in ce:
                        text.append(f"cond(G_gamma): {_fmt(ce['cond_Gg'])}")

            # Other fields
            if "method" in info:
                text.append(f"Method: {info['method']}")
            if "rss" in info:
                text.append(f"RSS: {info['rss']}")
            if "r2" in info:
                text.append(f"R^2: {info['r2']}")
            if "gamma" in info:
                text.append(f"Gamma: {info['gamma']}")
            if "wA" in info:
                text.append(f"wA: {info['wA']}")
            if "wO" in info:
                text.append(f"wO: {info['wO']}")
            if "lambda" in info:
                text.append(f"Lambda: {info['lambda']}")

        text.append("")
        text.append(f"Matrix B shape: {B_arr.shape}")
        text.append("B matrix:")

        max_rows = 12
        max_cols = 12
        B_show = B_arr

        if B_arr.ndim == 2 and (B_arr.shape[0] > max_rows or B_arr.shape[1] > max_cols):
            B_show = B_arr[:max_rows, :max_cols]
            text.append(f"(showing top-left {max_rows}x{max_cols})")

        text.append(np.array2string(B_show, precision=6, suppress_small=False))

        return "\n".join(text)



    def _flatten_B_blocks(self, B, K_list, K_y):
        """
        Flatten functional coefficient blocks according to spec.

        Storage convention:
            B has shape (D, K_y), where D = sum_j K_j.
            Each covariate block B_j is stored as (K_j, K_y).

        Flattening convention:
            - For each j:
                B_j -> transpose to (K_y, K_j)
                row-major vec
            - Concatenate over j
        """
        B = np.asarray(B)
        blocks = []
        offset = 0

        for K_j in K_list:
            Bj = B[offset:offset + K_j, :]   # shape (K_j, K_y)
            Bj = Bj.T                        # shape (K_y, K_j)
            blocks.append(Bj.reshape(-1, order="C"))
            offset += K_j

        return np.concatenate(blocks, axis=0)


    # ---------------- plotting helpers ----------------
    def _plot_functional_means(self, plot_data, mode_label):
        """
        Plots:
          - fitted O-environment mean      (orange solid)
          - fitted A-environment mean      (green solid) if present
          - observed mean Y^O              (blue dashed, drawn last)
        Adds zero-line + autoscale padding.
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        grid_Y = plot_data["grid_Y"]
        Y_mean_O = plot_data["Y_mean_O"]
        Y_mean_hat_O = plot_data["Y_mean_hat_O"]
        Y_mean_hat_A = plot_data.get("Y_mean_hat_A", None)

        fig, ax = plt.subplots(figsize=(10,5))

        # Fitted O-env
        ax.plot(grid_Y, Y_mean_hat_O,
                '-', linewidth=1.8,
                label="Mean Ŷ^O (fitted O-env)")

        # Fitted A-env (if present)
        if Y_mean_hat_A is not None:
            ax.plot(grid_Y, Y_mean_hat_A,
                    '-', linewidth=1.8,
                    label="Mean Ŷ^A (fitted A-env)")

        # Zero line for robust/synthetic modes
        ax.axhline(0, linestyle='--', linewidth=1.0, alpha=0.5)

        # Observed drawn last, dashed, thicker
        ax.plot(grid_Y, Y_mean_O,
                '--', linewidth=2.2,
                label="Mean Y^O (observed)")

        # Autoscale padding
        curves = [Y_mean_O, Y_mean_hat_O]
        if Y_mean_hat_A is not None:
            curves.append(Y_mean_hat_A)
        all_vals = np.concatenate(curves)
        ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
        spread = ymax - ymin
        margin = 0.05 * (spread if spread > 1e-12 else 1.0)
        ax.set_ylim(ymin - margin, ymax + margin)

        # Decorations
        ax.set_title(f"Functional regression – {mode_label}", fontsize=14)
        ax.set_xlabel("t")
        ax.set_ylabel("Y(t)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        plt.show(block=False)

    def _plot_scores(self, plot_data, mode_label):
        """
        Score-plots för:
          - X^(i): O/A/worst-risk (robust & synthetic), bara O i klassisk
          - Y: O/A/worst-risk, där det finns
        Vi ritar första två score-koordinaterna (kolumn 0 vs 1).
        """
        if not HAS_MPL:
            messagebox.showinfo("Plot not available",
                                "matplotlib not installed.")
            return

        score_sets = plot_data.get("score_plots", [])
        if not score_sets:
            return

        # covariate-score plots
        for s in score_sets:
            scores_O = s.get("scores_O")
            scores_A = s.get("scores_A")
            scores_WR = s.get("scores_WR")
            name = s.get("name", "X")

            if scores_O is None:
                continue
            scores_O = np.asarray(scores_O)
            if scores_O.ndim != 2 or scores_O.shape[1] < 2:
                continue

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(scores_O[:, 0], scores_O[:, 1],
                       alpha=0.6, label="O scores")

            if scores_A is not None:
                scores_A = np.asarray(scores_A)
                if scores_A.ndim == 2 and scores_A.shape[1] >= 2:
                    ax.scatter(scores_A[:, 0], scores_A[:, 1],
                               alpha=0.6, marker="x", label="A scores")

            if scores_WR is not None:
                scores_WR = np.asarray(scores_WR)
                if scores_WR.ndim == 2 and scores_WR.shape[1] >= 2:
                    ax.scatter(scores_WR[:, 0], scores_WR[:, 1],
                               alpha=0.6, marker="+", label="worst-risk scores")

            ax.set_xlabel("score 1")
            ax.set_ylabel("score 2")
            ax.set_title(f"Scores for {name} – {mode_label}")
            ax.grid(True, alpha=0.3)
            ax.legend()
            plt.tight_layout()

        # Y-score plot (om finns)
        Y_scores = plot_data.get("Y_scores", None)
        if Y_scores is not None:
            Y_O = Y_scores.get("O")
            if Y_O is not None:
                Y_O = np.asarray(Y_O)
                if Y_O.ndim == 2 and Y_O.shape[1] >= 2:
                    Y_A = Y_scores.get("A")
                    Y_WR = Y_scores.get("WR")

                    fig, ax = plt.subplots(figsize=(6, 5))
                    ax.scatter(Y_O[:, 0], Y_O[:, 1],
                               alpha=0.6, label="Y^O scores")
                    if Y_A is not None:
                        Y_A = np.asarray(Y_A)
                        if Y_A.ndim == 2 and Y_A.shape[1] >= 2:
                            ax.scatter(Y_A[:, 0], Y_A[:, 1],
                                       alpha=0.6, marker="x",
                                       label="Y^A scores")
                    if Y_WR is not None:
                        Y_WR = np.asarray(Y_WR)
                        if Y_WR.ndim == 2 and Y_WR.shape[1] >= 2:
                            ax.scatter(Y_WR[:, 0], Y_WR[:, 1],
                                       alpha=0.6, marker="+",
                                       label="Y worst-risk")
                    ax.set_xlabel("score 1")
                    ax.set_ylabel("score 2")
                    ax.set_title(f"Y scores – {mode_label}")
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    plt.tight_layout()

        plt.show(block=False)

    # ---------------- Formatting output ----------------

    def _format_scalar_output(self, beta, info, mode="classical"):
        text = [f"Mode: {mode}",
                f"Dimension D: {info['D']}",
                f"Condition number: {info['condition']:.3e}",
                f"Method: {info['method']}",
                f"RSS: {info.get('rss_O', info.get('rss', float('nan'))):.4f}",
                f"R^2: {info.get('r2_O', info.get('r2', float('nan'))):.4f}"]
        if "gamma" in info:
            text.append(f"Gamma: {info['gamma']:.4g}")
            text.append(f"wA: {info['wA']:.4g}, wO: {info['wO']:.4g}")
        if "lambda" in info:
            text.append(f"Lambda: {info['lambda']:.4g}")
        text.append("\nBeta coefficients:\n" + str(beta))
        return "\n".join(text)

    def _beta_heatmap_functional(self):
        # ============================================================
        # Functional beta heatmap
        # Exactly ONE figure per call
        # Mode-deterministic: classical vs robust/synthetic
        # ============================================================

        if self.target_type.get() != "functional":
            messagebox.showerror("Error", "β heatmap is only defined for functional Y.")
            return

        if (
            self.last_beta_kernels is None
            or self.last_grid_X_list is None
            or self.last_grid_Y is None
        ):
            messagebox.showerror(
                "Error",
                "No functional β available. Run regression first."
            )
            return

        import numpy as np
        import matplotlib.pyplot as plt

        mode = self.mode_var.get()

        # ---- use ONLY current state ----
        beta_current = self.last_beta_kernels
        grid_Y = np.asarray(self.last_grid_Y)

        # For now: plot ONE covariate at a time (j = 0)
        j = 0
        K_cur = np.asarray(beta_current[j])
        grid_X = np.asarray(self.last_grid_X_list[j])

        # Optional stored classical kernel
        K_O = None
        if hasattr(self, "last_beta_kernels_O") and self.last_beta_kernels_O is not None:
            if j < len(self.last_beta_kernels_O):
                K_O = np.asarray(self.last_beta_kernels_O[j])

        # ============================================================
        # CLASSICAL MODE
        # ============================================================
        if mode == "classical":
            vmax = np.max(np.abs(K_cur))

            fig, ax = plt.subplots(figsize=(7, 4))

            im = ax.imshow(
                K_cur,
                origin="lower",
                aspect="auto",
                extent=[
                    grid_X.min(), grid_X.max(),
                    grid_Y.min(), grid_Y.max()
                ],
                vmin=-vmax,
                vmax=vmax,
            )

            ax.set_title(r"$\beta^{O}(s,t)$")
            ax.set_xlabel("s")
            ax.set_ylabel("t")
            fig.colorbar(im, ax=ax, shrink=0.85)

            fig.suptitle("Functional β heatmap — classical")
            plt.tight_layout()
            plt.show()
            return

        # ============================================================
        # ROBUST / SYNTHETIC MODE
        # ============================================================

        # Try to reconstruct β^O from the MOST RECENT robust run (no need to run classical)
        if K_O is None:
            try:
                info = getattr(self, "last_info", None)
                if isinstance(info, dict):
                    cross = info.get("cross_env", None)
                    B_O = None if cross is None else cross.get("B_O", None)

                    phi_Y = info.get("phi_Y", None)
                    phi_X_list = info.get("phi_X_list", None)

                    if (B_O is not None) and (phi_Y is not None) and (phi_X_list is not None):
                        B_O = np.asarray(B_O)
                        phi_Y = np.asarray(phi_Y)
                        phi_X = np.asarray(phi_X_list[j])

                        # rows of B_O are concatenated blocks matching phi_X_list
                        off = 0
                        for phi in phi_X_list[:j]:
                            off += int(np.asarray(phi).shape[0])
                        Ki = int(phi_X.shape[0])

                        B_i = B_O[off:off + Ki, :]          # (Ki, Ky)
                        K_O = phi_Y.T @ B_i.T @ phi_X       # (mY, mX)
            except Exception:
                K_O = None

        # If no β^O baseline is available, just plot β^WR and exit (no error)
        if K_O is None:
            vmax = np.max(np.abs(K_cur))

            fig, ax = plt.subplots(figsize=(7, 4))
            im = ax.imshow(
                K_cur,
                origin="lower",
                aspect="auto",
                extent=[
                    grid_X.min(), grid_X.max(),
                    grid_Y.min(), grid_Y.max()
                ],
                vmin=-vmax,
                vmax=vmax,
            )
            ax.set_title(r"$\beta^{WR}(s,t)$")
            ax.set_xlabel("s")
            ax.set_ylabel("t")
            fig.colorbar(im, ax=ax, shrink=0.85)

            fig.suptitle(f"Functional β heatmap — {mode} (no β^O baseline)")
            plt.tight_layout()
            plt.show()
            return

        vmax = np.max(np.abs(np.concatenate([K_cur.ravel(), K_O.ravel()])))

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

        # --- β^WR ---
        im0 = axes[0].imshow(
            K_cur,
            origin="lower",
            aspect="auto",
            extent=[
                grid_X.min(), grid_X.max(),
                grid_Y.min(), grid_Y.max()
            ],
            vmin=-vmax,
            vmax=vmax,
        )
        axes[0].set_title(r"$\beta^{WR}(s,t)$")
        axes[0].set_xlabel("s")
        axes[0].set_ylabel("t")

        # --- β^O ---
        im1 = axes[1].imshow(
            K_O,
            origin="lower",
            aspect="auto",
            extent=[
                grid_X.min(), grid_X.max(),
                grid_Y.min(), grid_Y.max()
            ],
            vmin=-vmax,
            vmax=vmax,
        )
        axes[1].set_title(r"$\beta^{O}(s,t)$")
        axes[1].set_xlabel("s")

        # --- difference ---
        im2 = axes[2].imshow(
            K_cur - K_O,
            origin="lower",
            aspect="auto",
            extent=[
                grid_X.min(), grid_X.max(),
                grid_Y.min(), grid_Y.max()
            ],
        )
        axes[2].set_title(r"$\beta^{WR}-\beta^{O}$")
        axes[2].set_xlabel("s")
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        divider = make_axes_locatable(axes[2])
        cax = divider.append_axes("right", size="4%", pad=0.1)
        fig.colorbar(im0, cax=cax)
        #fig.colorbar(im0, ax=axes, shrink=0.85)
        fig.suptitle(f"Functional β heatmaps — {mode}")
        plt.tight_layout()
        plt.show()


    def _save_beta_npz(self):
        """
        Save the most recent β result to a .npz file.
        Stores all available representations (scalar β, B, beta_kernels, grids).
        """

        if (
            self.last_beta_scalar is None
            and self.last_B is None
            and self.last_beta_kernels is None
        ):
            messagebox.showerror(
                "Error",
                "No regression results available. Run regression first."
            )
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".npz",
            filetypes=[("NumPy archive", "*.npz")],
            title="Save β to file"
        )

        if not path:
            return  # user cancelled

        import numpy as np
        import time

        save_dict = {}

        # ---- Metadata ----
        save_dict["timestamp"] = np.array([time.time()])
        save_dict["mode"] = np.array([self.mode_var.get()])
        save_dict["target_type"] = np.array([self.target_type.get()])
        save_dict["gamma"] = np.array([float(self.gamma_var.get())])
        save_dict["lambda"] = np.array([float(self.lambda_var.get())])

        # ---- Scalar β ----
        if self.last_beta_scalar is not None:
            save_dict["beta_scalar"] = np.asarray(self.last_beta_scalar)

        # ---- Functional score-space B ----
        if self.last_B is not None:
            save_dict["B"] = np.asarray(self.last_B)

        # ---- Functional kernel β_i(t,τ) ----
        if self.last_beta_kernels is not None:
            for i, beta_i in enumerate(self.last_beta_kernels):
                save_dict[f"beta_kernel_{i}"] = np.asarray(beta_i)

        # ---- Grids ----
        if self.last_grid_Y is not None:
            save_dict["grid_Y"] = np.asarray(self.last_grid_Y)

        if self.last_grid_X_list is not None:
            for i, g in enumerate(self.last_grid_X_list):
                save_dict[f"grid_X_{i}"] = np.asarray(g)

        try:
            np.savez(path, **save_dict)
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to save file:\n{e}"
            )
            return

        messagebox.showinfo(
            "Success",
            f"β saved to:\n{path}"
        )


    def _beta_diagnostics(self):
        """
        Dispatch beta diagnostics depending on target type.
        """
        mode = self.mode_var.get()
        target_type = self.target_type.get()

        if mode != "robust":
            messagebox.showerror(
                "Error",
                "β diagnostics requires Robust mode (two environments)."
            )
            return

        if target_type == "scalar":
            self._beta_diag_env_scalar()
        else:
            self._beta_diag_env_functional_custom()

    def _predict_train(self):
        """
        Predict on the currently loaded training data paths (O; and A if robust mode).
        Stores predictions/residuals/metrics in self.last_* fields and prints a short summary.
        """
        grid_Y_O = None
        grid_Y_A = None
        Y_O = None
        Y_A = None
        from tkinter import messagebox

        if self.target_type.get() == "scalar":
            if getattr(self, "last_beta_scalar", None) is None:
                messagebox.showerror("Error", "No scalar β available. Run regression first.")
                return
        else:
            if getattr(self, "last_B", None) is None:
                messagebox.showerror("Error", "No B available. Run regression first.")
                return
            if self.last_muY is None:
                messagebox.showerror("Error", "No muY stored. Run regression first.")
                return

        # Load O data using the same helpers you already use
        # Load O (and possibly A) data by reusing the SAME logic as run_regression()
        try:
            mode = self.mode_var.get()
            mode_key = mode.strip().lower()
            target_type = self.target_type.get()

            p = int(self.p_var.get())
            if len(self.cov_rows) != p:
                messagebox.showerror(
                    "Error",
                    "Covariate widgets out of sync. Click 'Update covariates'."
                )
                return

            # --- covariates O (+ A if robust) ---
            X_O_list = []
            grid_X_O_list = []
            X_A_list = []
            grid_X_A_list = []

            for i, row in enumerate(self.cov_rows):
                xO_path = row["xO_var"].get()
                gO_path = row["gO_var"].get()
                if not xO_path or not gO_path:
                    raise ValueError(f"X_O and grid_X_O missing for covariate {i+1}.")
                Xi_O = load_array_from_csv(xO_path, expect_1d=False)
                gi_O = load_array_from_csv(gO_path, expect_1d=True)
                X_O_list.append(Xi_O)
                grid_X_O_list.append(gi_O)

                if mode_key == "robust":
                    xA_path = row["xA_var"].get()
                    gA_path = row["gA_var"].get()
                    if not xA_path or not gA_path:
                        raise ValueError(f"X_A and grid_X_A missing for covariate {i+1} in robust mode.")
                    Xi_A = load_array_from_csv(xA_path, expect_1d=False)
                    gi_A = load_array_from_csv(gA_path, expect_1d=True)
                    X_A_list.append(Xi_A)
                    grid_X_A_list.append(gi_A)

            # --- target O (+ A if robust) ---
            if not self.y_O_file_var.get():
                raise ValueError("Y_O file missing.")

            if target_type == "scalar":
                y_O = load_array_from_csv(self.y_O_file_var.get(), expect_1d=True)
                y_A = None
                if mode_key == "robust":
                    if not self.y_A_file_var.get():
                        raise ValueError("Y_A file missing in robust mode.")
                    y_A = load_array_from_csv(self.y_A_file_var.get(), expect_1d=True)

            else:
                if not self.grid_y_O_file_var.get():
                    raise ValueError("grid_Y_O missing for functional Y.")
                Y_O = load_array_from_csv(self.y_O_file_var.get(), expect_1d=False)
                grid_Y_O = load_array_from_csv(self.grid_y_O_file_var.get(), expect_1d=True)

                # store mean/grid for prediction
                self.last_muY = np.mean(Y_O, axis=0)
                self.last_grid_Y = grid_Y_O

                Y_A = None
                grid_Y_A = None
                if mode_key == "robust":
                    if not self.y_A_file_var.get():
                        raise ValueError("Y_A file missing in robust mode.")
                    if not self.grid_y_A_file_var.get():
                        raise ValueError("grid_Y_A missing in robust mode.")
                    Y_A = load_array_from_csv(self.y_A_file_var.get(), expect_1d=False)
                    grid_Y_A = load_array_from_csv(self.grid_y_A_file_var.get(), expect_1d=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load O data for prediction:\n{e}")
            return


        # Pull current basis config from GUI (must match the model you fitted)
        K_list = list(self.last_K_list)
        basis_list = list(self.last_basis_list)
        degree_list = list(self.last_degree_list)

        try:
            import logic  

            if self.target_type.get() == "scalar":
                y_hat_O = logic.predict_scalar(
                    X_O_list, grid_X_O_list,
                    self.last_beta_scalar,
                    K_list, basis_list, degree_list,
                    center=True,
                    muX_list=None,
                )
                resid_O = logic.compute_residuals(y_O, y_hat_O)
                metrics_O = logic.compute_metrics_scalar(
                    y_O, y_hat_O,
                    p_effective=int(sum(K_list)),
                )
                self.last_pred_O = y_hat_O
                self.last_resid_O = resid_O
                self.last_metrics_O = metrics_O

                self._append_results(
                    f"[PRED O] mse={metrics_O['mse']:.6g} r2={metrics_O['r2']:.6g} adj_r2={metrics_O['adj_r2']:.6g}\n"
                )

            else:
                basis_y = self.last_basis_y
                K_y = int(self.last_K_y)
                degree_y = self.last_degree_y

                # If basis_y == FPCA, prediction requires stored phi_Y
                phi_Y = getattr(self, "last_phi_Y", None)

                Y_hat_O = logic.predict_functional(
                    X_O_list, grid_X_O_list,
                    self.last_B,
                    grid_Y_O,
                    K_list, basis_list, degree_list,
                    K_y, basis_y, degree_y,
                    center=True,
                    muX_list=None,
                    muY=self.last_muY,
                    phi_Y=phi_Y,
                )
                resid_O = logic.compute_residuals(Y_O, Y_hat_O)
                metrics_O = logic.compute_metrics_functional(Y_O, Y_hat_O, grid_Y_O)

                self.last_pred_O = Y_hat_O
                self.last_resid_O = resid_O
                self.last_metrics_O = metrics_O

                self._append_results(
                    f"[PRED O] imse={metrics_O['imse']:.6g}\n"
                )

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")
            return

        # Robust mode: also predict on A if available
        if mode_key == "robust":
            # A-data was already loaded earlier in this method (inside the big try-block).
            # If A is missing, skip A-prediction cleanly.
            if not X_A_list or not grid_X_A_list:
                self._append_results("[PRED A] skipped (no A data loaded)\n")
                return

            if self.target_type.get() == "scalar":
                if y_A is None:
                    self._append_results("[PRED A] skipped (y_A missing)\n")
                    return
            else:
                if Y_A is None or grid_Y_A is None:
                    self._append_results("[PRED A] skipped (Y_A/grid_Y_A missing)\n")
                    return


            try:
                import logic

                if self.target_type.get() == "scalar":
                    y_hat_A = logic.predict_scalar(
                        X_A_list, grid_X_A_list,
                        self.last_beta_scalar,
                        K_list, basis_list, degree_list,
                        center=True,
                        muX_list=None,
                    )
                    resid_A = logic.compute_residuals(y_A, y_hat_A)
                    metrics_A = logic.compute_metrics_scalar(
                        y_A, y_hat_A,
                        p_effective=int(sum(K_list)),
                    )
                    self.last_pred_A = y_hat_A
                    self.last_resid_A = resid_A
                    self.last_metrics_A = metrics_A

                    self._append_results(
                        f"[PRED A] mse={metrics_A['mse']:.6g} r2={metrics_A['r2']:.6g} adj_r2={metrics_A['adj_r2']:.6g}\n"
                    )
                else:
                    basis_y = self.last_basis_y
                    K_y = int(self.last_K_y)
                    degree_y = self.last_degree_y
                    phi_Y = getattr(self, "last_phi_Y", None)

                    # Note: we assume grid_Y_A == grid_Y_O 
                    Y_hat_A = logic.predict_functional(
                        X_A_list, grid_X_A_list,
                        self.last_B,
                        grid_Y_A,
                        K_list, basis_list, degree_list,
                        K_y, basis_y, degree_y,
                        center=True,
                        muX_list=None,
                        muY=self.last_muY,
                        phi_Y=phi_Y,
                    )
                    resid_A = logic.compute_residuals(Y_A, Y_hat_A)
                    metrics_A = logic.compute_metrics_functional(Y_A, Y_hat_A, grid_Y_A)

                    self.last_pred_A = Y_hat_A
                    self.last_resid_A = resid_A
                    self.last_metrics_A = metrics_A

                    self._append_results(
                        f"[PRED A] imse={metrics_A['imse']:.6g}\n"
                    )

            except Exception as e:
                messagebox.showerror("Error", f"Prediction on A failed:\n{e}")
                return

    def _predict_test(self):
        """
        Predict on explicitly provided TEST file paths.
        Does NOT re-fit. Uses last fitted coefficients (last_beta_scalar / last_B).
        Writes metrics to Results box as [PRED TEST O] and (if robust test provided) [PRED TEST A].
        """
        from tkinter import messagebox

        if self.target_type.get() == "scalar":
            if getattr(self, "last_beta_scalar", None) is None:
                messagebox.showerror("Error", "No scalar β available. Run regression first.")
                return
        else:
            if getattr(self, "last_B", None) is None:
                messagebox.showerror("Error", "No B available. Run regression first.")
                return
            if getattr(self, "last_muY", None) is None:
                messagebox.showerror("Error", "No muY stored. Run regression first.")
                return

        try:
            mode = self.mode_var.get()
            mode_key = mode.strip().lower()
            target_type = self.target_type.get()

            p = int(self.p_var.get())
            if len(self.cov_rows) != p:
                messagebox.showerror(
                    "Error",
                    "Covariate widgets out of sync. Click 'Update covariates'."
                )
                return

            # --- covariates TEST O (+ A if robust and provided) ---
            X_O_list = []
            grid_X_O_list = []
            X_A_list = []
            grid_X_A_list = []

            for i, row in enumerate(self.cov_rows):
                if "xO_test_var" not in row or "gO_test_var" not in row:
                    raise ValueError("Test covariate vars missing (rebuild covariates / restart app).")

                xO_path = row["xO_test_var"].get()
                gO_path = row["gO_test_var"].get()
                if not xO_path or not gO_path:
                    raise ValueError(f"TEST X_O and grid_X_O missing for covariate {i+1}.")
                Xi_O = load_array_from_csv(xO_path, expect_1d=False)
                gi_O = load_array_from_csv(gO_path, expect_1d=True)
                X_O_list.append(Xi_O)
                grid_X_O_list.append(gi_O)

                if mode_key == "robust":
                    xA_path = row["xA_test_var"].get() if "xA_test_var" in row else ""
                    gA_path = row["gA_test_var"].get() if "gA_test_var" in row else ""
                    if xA_path and gA_path:
                        Xi_A = load_array_from_csv(xA_path, expect_1d=False)
                        gi_A = load_array_from_csv(gA_path, expect_1d=True)
                        X_A_list.append(Xi_A)
                        grid_X_A_list.append(gi_A)

            # --- target TEST O (+ A if robust and provided) ---
            if target_type == "scalar":
                if not self.y_O_test_file_var.get():
                    raise ValueError("TEST y_O missing.")
                y_O = load_array_from_csv(self.y_O_test_file_var.get(), expect_1d=True)

                y_A = None
                if mode_key == "robust" and self.y_A_test_file_var.get():
                    y_A = load_array_from_csv(self.y_A_test_file_var.get(), expect_1d=True)

            else:
                if not self.y_O_test_file_var.get() or not self.grid_y_O_test_file_var.get():
                    raise ValueError("TEST Y_O and/or grid_Y_O missing for functional Y.")
                Y_O = load_array_from_csv(self.y_O_test_file_var.get(), expect_1d=False)
                grid_Y_O = load_array_from_csv(self.grid_y_O_test_file_var.get(), expect_1d=True)

                Y_A = None
                grid_Y_A = None
                if mode_key == "robust" and self.y_A_test_file_var.get() and self.grid_y_A_test_file_var.get():
                    Y_A = load_array_from_csv(self.y_A_test_file_var.get(), expect_1d=False)
                    grid_Y_A = load_array_from_csv(self.grid_y_A_test_file_var.get(), expect_1d=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load TEST data for prediction:\n{e}")
            return

        # Use last fitted basis config (must match the fitted model)
        try:
            K_list = list(self.last_K_list)
            basis_list = list(self.last_basis_list)
            degree_list = list(self.last_degree_list)
        except Exception:
            messagebox.showerror("Error", "Missing last basis config. Run regression first.")
            return

        try:
            import logic

            # Prefer training means if stored; otherwise logic may center using test means
            muX_list = getattr(self, "last_muX_list", None)

            if target_type == "scalar":
                y_hat_O = logic.predict_scalar(
                    X_O_list, grid_X_O_list,
                    self.last_beta_scalar,
                    K_list, basis_list, degree_list,
                    center=True,
                    muX_list=muX_list,
                )
                resid_O = logic.compute_residuals(y_O, y_hat_O)
                metrics_O = logic.compute_metrics_scalar(
                    y_O, y_hat_O,
                    p_effective=int(sum(K_list)),
                )
                self.last_pred_test_O = y_hat_O
                self.last_resid_test_O = resid_O
                self.last_metrics_test_O = metrics_O

                self._append_results(
                    f"[PRED TEST O] mse={metrics_O['mse']:.6g} r2={metrics_O['r2']:.6g} adj_r2={metrics_O['adj_r2']:.6g}\n"
                )

            else:
                basis_y = self.last_basis_y
                K_y = int(self.last_K_y)
                degree_y = self.last_degree_y
                phi_Y = getattr(self, "last_phi_Y", None)

                Y_hat_O = logic.predict_functional(
                    X_O_list, grid_X_O_list,
                    self.last_B,
                    grid_Y_O,
                    K_list, basis_list, degree_list,
                    K_y, basis_y, degree_y,
                    center=True,
                    muX_list=muX_list,
                    muY=self.last_muY,
                    phi_Y=phi_Y,
                )
                resid_O = logic.compute_residuals(Y_O, Y_hat_O)
                metrics_O = logic.compute_metrics_functional(Y_O, Y_hat_O, grid_Y_O)

                self.last_pred_test_O = Y_hat_O
                self.last_resid_test_O = resid_O
                self.last_metrics_test_O = metrics_O

                self._append_results(
                    f"[PRED TEST O] imse={metrics_O['imse']:.6g}\n"
                )

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")
            return

        # Optional: robust TEST A if provided (both X_A and Y_A present)
        if mode_key == "robust" and X_A_list and grid_X_A_list:
            try:
                import logic
                muX_list = getattr(self, "last_muX_list", None)

                if target_type == "scalar":
                    if y_A is None:
                        self._append_results("[PRED TEST A] skipped (y_A test missing)\n")
                        return
                    y_hat_A = logic.predict_scalar(
                        X_A_list, grid_X_A_list,
                        self.last_beta_scalar,
                        K_list, basis_list, degree_list,
                        center=True,
                        muX_list=muX_list,
                    )
                    resid_A = logic.compute_residuals(y_A, y_hat_A)
                    metrics_A = logic.compute_metrics_scalar(
                        y_A, y_hat_A,
                        p_effective=int(sum(K_list)),
                    )
                    self.last_pred_test_A = y_hat_A
                    self.last_resid_test_A = resid_A
                    self.last_metrics_test_A = metrics_A

                    self._append_results(
                        f"[PRED TEST A] mse={metrics_A['mse']:.6g} r2={metrics_A['r2']:.6g} adj_r2={metrics_A['adj_r2']:.6g}\n"
                    )
                else:
                    if Y_A is None or grid_Y_A is None:
                        self._append_results("[PRED TEST A] skipped (Y_A/grid_Y_A test missing)\n")
                        return

                    basis_y = self.last_basis_y
                    K_y = int(self.last_K_y)
                    degree_y = self.last_degree_y
                    phi_Y = getattr(self, "last_phi_Y", None)

                    Y_hat_A = logic.predict_functional(
                        X_A_list, grid_X_A_list,
                        self.last_B,
                        grid_Y_A,
                        K_list, basis_list, degree_list,
                        K_y, basis_y, degree_y,
                        center=True,
                        muX_list=muX_list,
                        muY=self.last_muY,
                        phi_Y=phi_Y,
                    )
                    resid_A = logic.compute_residuals(Y_A, Y_hat_A)
                    metrics_A = logic.compute_metrics_functional(Y_A, Y_hat_A, grid_Y_A)

                    self.last_pred_test_A = Y_hat_A
                    self.last_resid_test_A = resid_A
                    self.last_metrics_test_A = metrics_A

                    self._append_results(
                        f"[PRED TEST A] imse={metrics_A['imse']:.6g}\n"
                    )

            except Exception as e:
                messagebox.showerror("Error", f"Prediction on TEST A failed:\n{e}")
                return

    def _plot_residuals(self):
        """
        Plot residual diagnostics for the last prediction.
        Scalar: residual vs fitted.
        Functional: mean residual curve; optionally overlays A if available.
        """
        from tkinter import messagebox

        if self.last_resid_O is None:
            messagebox.showerror("Error", "No residuals available. Click 'Predict (train)' first.")
            return

        if not HAS_MPL:
            messagebox.showerror("Error", "matplotlib is not available.")
            return

        import numpy as np
        import matplotlib.pyplot as plt

        if self.target_type.get() == "scalar":
            y_hat = np.asarray(self.last_pred_O, dtype=float).ravel()
            resid = np.asarray(self.last_resid_O, dtype=float).ravel()

            plt.figure()
            plt.scatter(y_hat, resid, s=12)
            plt.axhline(0.0)
            plt.xlabel("Fitted values (y_hat)")
            plt.ylabel("Residuals (y - y_hat)")
            plt.title("Residuals vs Fitted (O)")
            plt.show()

        else:
            # functional
            resid_O = np.asarray(self.last_resid_O, dtype=float)
            if resid_O.ndim != 2:
                messagebox.showerror("Error", "Functional residuals must be 2D (n, m).")
                return

            grid_Y = np.asarray(self.last_grid_Y, dtype=float).ravel() if getattr(self, "last_grid_Y", None) is not None else None
            if grid_Y is None:
                messagebox.showerror("Error", "Missing last_grid_Y for functional residual plot.")
                return

            mean_resid_O = np.mean(resid_O, axis=0)

            plt.figure()
            plt.plot(grid_Y, mean_resid_O, label="O mean residual")

            if self.last_resid_A is not None:
                resid_A = np.asarray(self.last_resid_A, dtype=float)
                if resid_A.ndim == 2 and resid_A.shape[1] == mean_resid_O.shape[0]:
                    mean_resid_A = np.mean(resid_A, axis=0)
                    plt.plot(grid_Y, mean_resid_A, label="A mean residual")

            plt.axhline(0.0)
            plt.xlabel("t")
            plt.ylabel("Mean residual")
            plt.title("Mean residual curve")
            plt.legend()
            plt.show()


    def _beta_diag_env_functional_custom(self):
        """
        Functional β-diagnostics (CUSTOM basis).

        Cross-environment coefficient-space diagnostics:
          1) Line plot of b_O, b_A, b_WR
          2) Bar plot of |b_A - b_O|
          3) Bar plot of (b_WR - b_A)

        This implements the default β-diagnostics defined in the spec.
        """

        # ------------------------------------------------------------
        # Sanity checks
        # ------------------------------------------------------------
        if self.mode_var.get() != "robust":
            messagebox.showerror(
                "Error",
                "β diagnostics requires Robust mode (two environments)."
            )
            return

        if self.target_type.get() != "functional":
            messagebox.showerror(
                "Error",
                "Functional β diagnostics require functional Y."
            )
            return

        if self.y_basis_mode.get().lower() == "fpca":
            messagebox.showerror(
                "Error",
                "β diagnostics not defined for FPCA basis."
            )
            return

        if self.last_info is None or "cross_env" not in self.last_info:
            messagebox.showerror(
                "Error",
                "Missing stored β coefficients. Run robust regression first."
            )
            return

        ce = self.last_info["cross_env"]

        B_O = ce.get("B_O")
        B_A = ce.get("B_A")
        B_WR = ce.get("B_WR")
        print("[GUI beta] B_O:", B_O.shape, "max|.|=", float(np.max(np.abs(B_O))), "||.||F=", float(np.linalg.norm(B_O)))
        print("[GUI beta] B_A:", B_A.shape, "max|.|=", float(np.max(np.abs(B_A))), "||.||F=", float(np.linalg.norm(B_A)))
        print("[GUI beta] B_WR:", B_WR.shape, "max|.|=", float(np.max(np.abs(B_WR))), "||.||F=", float(np.linalg.norm(B_WR)))
        if B_O is None or B_A is None or B_WR is None:
            messagebox.showerror(
                "Error",
                "Missing stored β coefficients. Run robust regression first."
            )
            return

        # ------------------------------------------------------------
        # Flatten coefficients according to spec
        # ------------------------------------------------------------
        K_list = self.last_K_list
        K_y = int(self.k_y_var.get())

        b_O = self._flatten_B_blocks(B_O, K_list, K_y)
        b_A = self._flatten_B_blocks(B_A, K_list, K_y)
        b_WR = self._flatten_B_blocks(B_WR, K_list, K_y)

        if not (len(b_O) == len(b_A) == len(b_WR)):
            messagebox.showerror(
                "Error",
                "Flattened β vectors have inconsistent lengths."
            )
            return

        # ------------------------------------------------------------
        # Diagnostics quantities
        # ------------------------------------------------------------
        instability = np.abs(b_A - b_O)
        wr_boost = b_WR - b_A

        # ------------------------------------------------------------
        # Plot
        # ------------------------------------------------------------
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        axes[0].plot(b_O, label=r"$b_O$")
        axes[0].plot(b_A, label=r"$b_A$")
        axes[0].plot(b_WR, label=r"$b_{WR}$")
        axes[0].set_title("Flattened β coefficients (O / A / WR)\n"
                          "Each block corresponds to one Y-basis row across all X-basis functions")
        axes[0].set_xlabel("Coefficient index (matrix B flattened row-by-row: Y-basis × X-basis)")
        axes[0].legend()

        axes[1].bar(np.arange(len(instability)), instability)
        axes[1].set_title(r"Instability: $|b_A - b_O|$")
        axes[1].set_xlabel("Coefficient index (matrix B flattened row-by-row: Y-basis × X-basis)")
        axes[2].bar(np.arange(len(wr_boost)), wr_boost)
        axes[2].set_title(r"Worst-risk boost: $b_{WR} - b_A$")
        axes[2].set_xlabel("Coefficient index (matrix B flattened row-by-row: Y-basis × X-basis)")

        plt.tight_layout()
        plt.show()




    def _beta_diag_env_scalar(self):
        if self.last_beta_O is None or self.last_beta_A is None or self.last_beta_WR is None:
            messagebox.showerror("Error", "Run ROBUST regression (scalar Y) first.")
            return

        import numpy as np
        import matplotlib.pyplot as plt

        bO = np.asarray(self.last_beta_O).ravel()
        bA = np.asarray(self.last_beta_A).ravel()
        bWR = np.asarray(self.last_beta_WR).ravel()

        if not (len(bO) == len(bA) == len(bWR)):
            messagebox.showerror("Error", "Beta vectors have inconsistent lengths.")
            return

        gamma = float(self.gamma_var.get())

        # Core diagnostics
        instab = np.abs(bA - bO)
        wr_boost = bWR - bA

        fig = plt.figure(figsize=(14, 4))

        ax1 = fig.add_subplot(131)
        ax1.plot(bO, linestyle='-', marker='o', label='b^O')
        ax1.plot(bA, linestyle='-', marker='o', label='b^A')
        ax1.plot(bWR, linestyle='-', marker='o', label='b^WR')
        ax1.set_title("β coefficients (O, A, WR)")
        ax1.set_xlabel("k")
        ax1.set_ylabel("value")
        ax1.legend()

        ax2 = fig.add_subplot(132)
        ax2.bar(np.arange(len(instab)), instab)
        ax2.set_title("|b^A - b^O| per component")
        ax2.set_xlabel("k")

        ax3 = fig.add_subplot(133)
        ax3.bar(np.arange(len(wr_boost)), wr_boost)
        ax3.set_title("b^WR - b^A per component")
        ax3.set_xlabel("k")

        fig.suptitle(f"β diagnostics (scalar Y), gamma={gamma:g}")
        plt.tight_layout()
        plt.show()

    def _score_diag_y(self):
        if self.last_plot_data is None:
            messagebox.showerror("Error", "Run regression first.")
            return

        Y_scores = self.last_plot_data.get("Y_scores", None)
        if Y_scores is None:
            messagebox.showerror("Error", "No Y-score information available.")
            return

        gamma = float(self.gamma_var.get())

        from logic import score_diagnostics_y
        score_diagnostics_y(Y_scores, gamma)

    def _score_diag_x(self, j):
        if self.last_plot_data is None:
            messagebox.showerror("Error", "Run regression first.")
            return

        score_plots = self.last_plot_data.get("score_plots", None)
        if score_plots is None or j >= len(score_plots):
            messagebox.showerror("Error", "No X-score information available.")
            return

        gamma = float(self.gamma_var.get())

        from logic import score_diagnostics_x
        score_diagnostics_x(score_plots[j], gamma)
    def _plot_gamma_risks_functional_robust_fixedKx(self):
        """
        Robust functional: plot IMSE_O(γ), IMSE_A(γ), J_IMSE(γ)
        where J_IMSE(γ) = (1-γ) IMSE_O(γ) + γ IMSE_A(γ).

        Uses SAME pipeline as robust functional fit:
          - centering on O
          - same basis config
          - tol_by_covariate SVD truncation fit on O, applied to A
          - solve policy: SVD-pinv in logic.robust_solve_B_from_moments
        """
        if not HAS_MPL:
            messagebox.showerror("Error", "matplotlib is not available (HAS_MPL=False).")
            return

        mode = self.mode_var.get()
        target_type = self.target_type.get()
        if mode != "robust" or target_type != "functional":
            messagebox.showerror("Error", "Only available for Robust mode with Functional Y.")
            return

        # gamma max
        try:
            gamma_max = float(self.gamma_plot_max_var.get())
            if gamma_max < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "γ-max must be a nonnegative real number.")
            return

        gamma_grid = np.linspace(0.0, float(gamma_max), 101)

        # parse per-covariate cutoffs (same style as run_regression)
        tol_by_covariate = {}
        for i, v in enumerate(self.cov_score_cutoff_vars):
            try:
                tol_i = float(v.get())
                if tol_i < 0:
                    raise ValueError
            except Exception:
                messagebox.showerror(
                    "Error",
                    f"Cutoff for Covariate {i+1} must be nonnegative (example: 1e-10)."
                )
                return
            tol_by_covariate[i] = tol_i

        # --- Load Y and grid ---
        if not self.y_O_file_var.get() or not self.y_A_file_var.get():
            messagebox.showerror("Error", "Y_O and Y_A must be set in robust mode.")
            return
        if not self.grid_y_O_file_var.get():
            messagebox.showerror("Error", "grid_Y_O must be set for functional Y.")
            return

        try:
            Y_O = load_array_from_csv(self.y_O_file_var.get(), expect_1d=False)
            Y_A = load_array_from_csv(self.y_A_file_var.get(), expect_1d=False)
            grid_Y = load_array_from_csv(self.grid_y_O_file_var.get(), expect_1d=True)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Y/grid: {e}")
            return

        # Optional: verify grid_Y_A matches if provided
        if self.grid_y_A_file_var.get():
            try:
                grid_Y_A = load_array_from_csv(self.grid_y_A_file_var.get(), expect_1d=True)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load grid_Y_A: {e}")
                return
            if not np.allclose(grid_Y, grid_Y_A):
                messagebox.showerror("Error", "Require grid_Y_O == grid_Y_A for this plot.")
                return

        # --- Y basis config ---
        try:
            K_y = int(self.k_y_var.get())
            if K_y <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "Invalid K_Y.")
            return

        if self.y_basis_mode.get() == "fpca":
            basis_y = "FPCA"
            degree_y = None
        else:
            basis_y = self.y_basis_var.get()
            if basis_y == "B-spline":
                try:
                    degree_y = int(self.y_bs_degree_var.get())
                    if degree_y < 0:
                        raise ValueError
                except Exception:
                    messagebox.showerror("Error", "Invalid B-spline degree for Y.")
                    return
            else:
                degree_y = None

        # --- Load X lists + configs ---
        try:
            p = int(self.p_var.get())
            if p <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "Invalid p.")
            return

        if len(self.cov_rows) != p:
            messagebox.showerror("Error", "Covariate rows out of sync. Click 'Update covariates'.")
            return

        X_O_list, grid_X_O_list = [], []
        X_A_list, grid_X_A_list = [], []
        K_list, basis_list, degree_list = [], [], []

        for i, row in enumerate(self.cov_rows):
            xO_path = row["xO_var"].get()
            gO_path = row["gO_var"].get()
            xA_path = row["xA_var"].get()
            gA_path = row["gA_var"].get()

            if not xO_path or not gO_path:
                messagebox.showerror("Error", f"Missing X_O or grid_X_O for covariate {i+1}.")
                return
            if not xA_path or not gA_path:
                messagebox.showerror("Error", f"Missing X_A or grid_X_A for covariate {i+1}.")
                return

            try:
                XO = load_array_from_csv(xO_path, expect_1d=False)
                XA = load_array_from_csv(xA_path, expect_1d=False)
                gO = load_array_from_csv(gO_path, expect_1d=True)
                gA = load_array_from_csv(gA_path, expect_1d=True)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load X/grid for covariate {i+1}: {e}")
                return

            X_O_list.append(XO)
            X_A_list.append(XA)
            grid_X_O_list.append(gO)
            grid_X_A_list.append(gA)

            try:
                Ki = int(row["Ki_var"].get())
                if Ki <= 0:
                    raise ValueError
            except Exception:
                messagebox.showerror("Error", f"Invalid K_i for covariate {i+1}.")
                return
            K_list.append(Ki)

            b = row["basis_var"].get()
            basis_list.append(b)

            if b == "B-spline":
                try:
                    deg = int(row["deg_var"].get())
                    if deg < 0:
                        raise ValueError
                except Exception:
                    messagebox.showerror("Error", f"Invalid B-spline degree for covariate {i+1}.")
                    return
            else:
                deg = None
            degree_list.append(deg)

        # --- Precompute + sweep (logic.py) ---
        # --- Sweep (logic.py): fixed-Kx or CV-selected-Kx depending on GUI ---
        use_cv = int(self.use_cv_var.get()) == 1

        try:
            if not use_cv:
                rep = logic.robust_functional_precompute_fixedKx(
                    X_O_list, grid_X_O_list,
                    X_A_list, grid_X_A_list,
                    Y_O, Y_A, grid_Y,
                    K_list, basis_list, degree_list,
                    K_y, basis_y, degree_y,
                    tol_mode="relative",
                    tol_by_covariate=tol_by_covariate,
                )
                out = logic.robust_functional_gamma_sweep_fixedKx(
                    rep,
                    gamma_grid,
                    ridge=0.0,
                    pinv_rcond=1e-12,
                )
                plot_title = "Robust functional: risks vs γ (fixed Kx)"
            else:
                cv = self._get_cv_settings()
                out = logic.robust_functional_gamma_sweep_cv_selected_Kx(
                    X_O_list=X_O_list,
                    grid_X_O_list=grid_X_O_list,
                    X_A_list=X_A_list,
                    grid_X_A_list=grid_X_A_list,
                    Y_O=Y_O,
                    Y_A=Y_A,
                    grid_Y=grid_Y,
                    basis_list=basis_list,
                    degree_list=degree_list,
                    K_y=K_y,
                    basis_y=basis_y,
                    degree_y=degree_y,
                    gamma_grid=gamma_grid,
                    F=cv["F"],
                    shuffle=cv["shuffle"],
                    seed=cv["seed"],
                    stratify_by_environment=cv["stratify"],
                    tol_mode="relative",
                    tol_by_covariate=tol_by_covariate,
                    ridge=0.0,
                    pinv_rcond=1e-12,
                )
                plot_title = "Robust functional: risks vs γ (CV-selected Kx)"
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Error", f"Gamma sweep failed:\n{e}")
            return

        g = np.asarray(out["gamma"], dtype=float)
        imse_O = np.asarray(out["imse_O"], dtype=float)
        imse_A = np.asarray(out["imse_A"], dtype=float)
        J = np.asarray(out["J_imse"], dtype=float)

        # --- Plot ---
        plt.figure(figsize=(10, 5))
        plt.plot(g, imse_O, label="IMSE_O(γ)")
        plt.plot(g, imse_A, label="IMSE_A(γ)")
        plt.plot(g, J, label="J_IMSE(γ)=(1−γ)IMSE_O+γIMSE_A")
        plt.xlabel("γ")
        plt.ylabel("IMSE")
        plt.title(plot_title)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
# ============================================================
#  Main
# ============================================================

def main():
    root = tk.Tk()
    app = FunctionalRegressionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
